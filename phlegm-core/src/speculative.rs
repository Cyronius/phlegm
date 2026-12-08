//! Drafter-independent sample-and-match policy (SERVER-SPECULATIVE).
//! Drafts never advance the sampler or reach the output callback.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeculativeMode {
    #[default]
    Off,
    Auto,
    Lookup,
    Mtp,
    Dflash2,
}

impl std::str::FromStr for SpeculativeMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "lookup" => Ok(Self::Lookup),
            "mtp" => Ok(Self::Mtp),
            "dflash2" => Ok(Self::Dflash2),
            _ => Err("speculative must be off, auto, lookup, mtp or dflash2".into()),
        }
    }
}

pub enum Draft {
    Tokens(Vec<u32>),
    /// Ask protocol 2 to append at most this many drafts after the emitted token.
    Bridge(usize),
}

pub trait Drafter {
    /// History includes the emitted token that has not yet been run.
    fn draft(&mut self, history: &[u32], max: usize) -> Draft;
    fn policy(&self, width: usize) -> SpecPolicy {
        SpecPolicy::new(width)
    }
}

pub struct NoneDrafter;
impl Drafter for NoneDrafter {
    fn draft(&mut self, _: &[u32], _: usize) -> Draft {
        Draft::Tokens(Vec::new())
    }
}

pub struct Bridge {
    pub max: usize,
    /// DFlash 2 drafts on every cycle: its policy never backs off on cost (SERVER-SPEC-COST).
    pub always: bool,
}
impl Drafter for Bridge {
    fn draft(&mut self, _: &[u32], max: usize) -> Draft {
        Draft::Bridge(max.min(self.max))
    }
    // A model draft's miss says little about the next draft, unlike a lookup miss.
    fn policy(&self, width: usize) -> SpecPolicy {
        SpecPolicy { cost_exempt: self.always, ..SpecPolicy::for_model_drafts(width) }
    }
}

pub struct Lookup {
    pub nmax: usize,
    pub nmin: usize,
    pub extend: bool,
    /// Pad an extended draft to the full budget with its last token. Without padding a draft
    /// holds only matched tokens, so a bridge with several verify widths can run a narrow pass.
    pub pad: bool,
}
impl Default for Lookup {
    fn default() -> Self {
        Self {
            nmax: 4,
            nmin: 2,
            extend: true,
            pad: true,
        }
    }
}
impl Drafter for Lookup {
    fn draft(&mut self, history: &[u32], max: usize) -> Draft {
        Draft::Tokens(self.lookup(history, max).1)
    }
}
impl Lookup {
    /// Port of stage 0's replay.py, checked against OPEN-SPEC-LOOKUP's 13 cases.
    pub fn lookup(&self, history: &[u32], k: usize) -> (usize, Vec<u32>) {
        let mut work = history.to_vec();
        let mut out = Vec::new();
        let mut first_n = 0;
        while out.len() < k {
            let mut found = None;
            for n in (self.nmin.max(1)..=self.nmax.min(work.len().saturating_sub(1))).rev() {
                let suffix = &work[work.len() - n..];
                if let Some(start) = (0..work.len() - n)
                    .rev()
                    .find(|&s| &work[s..s + n] == suffix)
                {
                    found = Some((n, start + n));
                    break;
                }
            }
            let Some((n, start)) = found else { break };
            if first_n == 0 {
                first_n = n;
            }
            let chunk = work[start..work.len().min(start + k - out.len())].to_vec();
            out.extend_from_slice(&chunk);
            work.extend(chunk);
            if !self.extend {
                break;
            }
        }
        if self.extend && self.pad && !out.is_empty() {
            out.resize(k, *out.last().unwrap());
        }
        (first_n, out)
    }
}

/// Long drafts for a block-route verify pass: chained matches of 4 tokens, never padded.
/// Shorter matches are common in prose and a rejected long pass costs several decode tokens.
pub struct LongLookup;
impl Drafter for LongLookup {
    fn draft(&mut self, history: &[u32], max: usize) -> Draft {
        let single = Lookup {
            nmax: 4,
            nmin: 4,
            extend: false,
            pad: false,
        };
        let mut work = history.to_vec();
        let mut out = Vec::new();
        while out.len() < max {
            let (n, chunk) = single.lookup(&work, max - out.len());
            if n == 0 || chunk.is_empty() {
                break;
            }
            work.extend_from_slice(&chunk);
            out.extend(chunk);
        }
        Draft::Tokens(out)
    }
}

/// Rows a cycle sends when the bridge has passes of several widths (ascending): a draft that
/// fills no pass exactly is cut to the widest pass it fills when `down`, else sent whole and
/// padded by the bridge to the next pass. One row is a plain step.
pub fn snap_rows(widths: &[usize], rows: usize, down: bool) -> usize {
    if rows <= 1 || widths.is_empty() || widths.contains(&rows) || !down {
        return rows;
    }
    widths.iter().copied().filter(|&w| w <= rows).max().unwrap_or(1)
}

pub trait DraftPolicy {
    fn max_draft(&mut self, remaining: usize, room: usize) -> usize;
    /// Drafts shorter than this are dropped, and the cycle runs one row.
    fn min_draft(&self) -> usize {
        0
    }
    fn observe(&mut self, drafted: usize, accepted: usize);
    /// A cycle's wall time: `drafted` draft rows, `emitted` tokens it produced (SERVER-SPEC-COST).
    fn observe_time(&mut self, _drafted: usize, _emitted: usize, _ms: f64) {}
}

/// Bounded per-request backoff: halve the budget after a rejection; after a
/// completely rejected draft, run two width-one cycles before probing again.
/// Model drafts skip those cycles while the running acceptance stays at or above `floor`.
pub struct SpecPolicy {
    ceiling: usize,
    budget: usize,
    cooldown: usize,
    rate: f32,
    floor: f32,
    // SERVER-SPEC-COST: the measured price of a cycle. Drafting pays only while a drafted cycle's tokens per
    // millisecond beat a plain step's; below that the policy runs plain steps and probes again later.
    draft_ms: Option<f64>,
    draft_tokens: f64,
    plain_ms: Option<f64>,
    drafted_cycles: usize,
    cost_exempt: bool,
}
impl SpecPolicy {
    pub fn new(width: usize) -> Self {
        let ceiling = width.saturating_sub(1);
        Self {
            ceiling,
            budget: ceiling,
            cooldown: 0,
            rate: 1.0,
            floor: f32::INFINITY,
            draft_ms: None,
            draft_tokens: 0.0,
            plain_ms: None,
            drafted_cycles: 0,
            cost_exempt: false,
        }
    }
    /// Plain steps to run before drafting is tried again once it measured slower than plain decode.
    const PROBE_AFTER: usize = 16;
    /// A cycle's wall time: `drafted` draft rows, `emitted` tokens it produced (SERVER-SPEC-COST).
    fn cost_observe(&mut self, drafted: usize, emitted: usize, ms: f64) {
        if self.cost_exempt {
            return;
        }
        let ema = |old: Option<f64>, x: f64| Some(old.map_or(x, |o| 0.8 * o + 0.2 * x));
        if drafted == 0 {
            self.plain_ms = ema(self.plain_ms, ms);
            return;
        }
        self.drafted_cycles += 1;
        self.draft_ms = ema(self.draft_ms, ms);
        self.draft_tokens = if self.drafted_cycles == 1 { emitted as f64 } else { 0.8 * self.draft_tokens + 0.2 * emitted as f64 };
        let Some(plain) = self.plain_ms else {
            // nothing to compare with yet: one plain step after a few drafted cycles measures it
            if self.drafted_cycles == 4 {
                self.cooldown = self.cooldown.max(1);
            }
            return;
        };
        let draft = self.draft_ms.unwrap();
        if self.drafted_cycles >= 4 && self.draft_tokens / draft < 1.0 / plain {
            self.cooldown = self.cooldown.max(Self::PROBE_AFTER);
            self.drafted_cycles = 2;     // a probe gets two cycles to show it pays before backing off again
        }
    }
    /// A drafted cycle costs about 1.5 plain steps (Qwen3.6-35B-A3B MTP, XDNA2), so it loses below half accepted.
    pub fn for_model_drafts(width: usize) -> Self {
        Self {
            floor: 0.5,
            ..Self::new(width)
        }
    }
}
impl DraftPolicy for SpecPolicy {
    fn observe_time(&mut self, drafted: usize, emitted: usize, ms: f64) {
        self.cost_observe(drafted, emitted, ms);
    }
    fn max_draft(&mut self, remaining: usize, room: usize) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        self.budget
            .min(remaining.saturating_sub(1))
            .min(room.saturating_sub(1))
    }
    fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.rate = 0.875 * self.rate + 0.125 * accepted as f32 / drafted as f32;
        if accepted < drafted {
            self.budget = (self.budget / 2).max(1).min(self.ceiling);
            if accepted == 0 && self.rate < self.floor {
                self.cooldown = 2;
            }
        } else {
            self.budget = (self.budget + 1).min(self.ceiling);
        }
    }
}

/// Pacing for long drafts. A pass has a large fixed cost, so it pays only when most of a long draft is
/// accepted. After a pass that accepts less than half, plain decode runs for a cooldown that doubles each
/// time (8 to 256 tokens), which bounds the loss on text that does not repeat.
pub struct LongPolicy {
    floor: usize,
    ceiling: usize,
    budget: usize,
    cooldown: usize,
    penalty: usize,
}
impl LongPolicy {
    pub fn new(min_rows: usize, max_rows: usize) -> Self {
        let ceiling = max_rows.saturating_sub(1);
        Self {
            floor: min_rows.saturating_sub(1).clamp(1, ceiling.max(1)),
            ceiling,
            budget: ceiling,
            cooldown: 0,
            penalty: 8,
        }
    }
}
impl DraftPolicy for LongPolicy {
    fn max_draft(&mut self, remaining: usize, room: usize) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        let k = self
            .budget
            .min(remaining.saturating_sub(1))
            .min(room.saturating_sub(1));
        if k < self.floor {
            0
        } else {
            k
        }
    }
    fn min_draft(&self) -> usize {
        self.floor
    }
    fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if accepted == drafted {
            self.budget = (self.budget * 2 + 1).min(self.ceiling);
            self.penalty = 8;
        } else if accepted * 2 >= drafted {
            self.budget = (self.budget / 2).max(self.floor);
        } else {
            self.budget = self.floor;
            self.cooldown = self.penalty;
            self.penalty = (self.penalty * 2).min(256);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_matches_all_replay_fixtures() {
        let cases: serde_json::Value = serde_json::from_str(include_str!(
            "../../open-kernels/specs/open-engine/tests/fixtures/spec_lookup_cases.json"
        ))
        .unwrap();
        assert_eq!(cases["cases"].as_array().unwrap().len(), 13);
        for c in cases["cases"].as_array().unwrap() {
            let ids = |key: &str| {
                c[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>()
            };
            let lookup = Lookup {
                nmax: c["nmax"].as_u64().unwrap() as usize,
                nmin: c["nmin"].as_u64().unwrap() as usize,
                extend: c["extend"].as_bool().unwrap(),
                pad: true,
            };
            assert_eq!(
                lookup.lookup(&ids("hist"), c["k"].as_u64().unwrap() as usize),
                (c["n"].as_u64().unwrap() as usize, ids("drafts")),
                "{}",
                c["what"]
            );
        }
        assert_eq!(Lookup::default().lookup(&[], 3), (0, vec![]));
        let unpadded = Lookup {
            pad: false,
            ..Lookup::default()
        };
        assert_eq!(Lookup::default().lookup(&[7, 8, 9, 7, 8], 3).1, vec![9, 7, 8]);
        assert_eq!(unpadded.lookup(&[5, 1, 2, 1, 2], 3).1.len(), 3);
        assert_eq!(unpadded.lookup(&[1, 2, 3, 1, 2], 3).1, vec![3, 1, 2]);
        assert_eq!(snap_rows(&[2, 4], 3, true), 2);
        assert_eq!(snap_rows(&[2, 4], 3, false), 3);
        assert_eq!(snap_rows(&[2, 4], 4, true), 4);
        assert_eq!(snap_rows(&[2, 4], 1, true), 1);
        assert_eq!(Lookup::default().lookup(&[1, 2, 1, 2], 0), (0, vec![]));
    }
    #[test]
    fn policy_bounds_and_backs_off() {
        let mut p = SpecPolicy::new(4);
        assert_eq!(p.max_draft(20, 20), 3);
        assert_eq!(p.max_draft(2, 20), 1);
        assert_eq!(p.max_draft(20, 1), 0);
        p.observe(3, 0);
        assert_eq!(p.max_draft(20, 20), 0);
        assert_eq!(p.max_draft(20, 20), 0);
        assert_eq!(p.max_draft(20, 20), 1);
        p.observe(1, 1);
        assert_eq!(p.max_draft(20, 20), 2);
        assert_eq!(SpecPolicy::new(16).max_draft(100, 100), 15);
    }
    #[test]
    fn drafting_backs_off_when_a_drafted_cycle_costs_more_than_its_tokens() {
        // plain step 73 ms; a drafted cycle 138 ms for 1.8 tokens is 76.7 ms a token: slower, so plain steps follow
        let mut p = SpecPolicy::for_model_drafts(2);
        for _ in 0..4 {
            assert_eq!(p.max_draft(100, 100), 1);
            p.observe_time(1, 2, 138.0);
        }
        assert_eq!(p.max_draft(100, 100), 0, "one plain step to measure plain decode");
        p.observe_time(0, 1, 73.0);
        assert_eq!(p.max_draft(100, 100), 1);
        p.observe_time(1, 1, 138.0);
        assert_eq!(p.max_draft(100, 100), 0, "slower than plain: back off");
        for _ in 0..SpecPolicy::PROBE_AFTER - 1 {
            assert_eq!(p.max_draft(100, 100), 0);
            p.observe_time(0, 1, 73.0);
        }
        assert_eq!(p.max_draft(100, 100), 1, "probe again");
        // a cheap cycle that pays keeps drafting
        let mut q = SpecPolicy::for_model_drafts(2);
        q.observe_time(0, 1, 73.0);
        for _ in 0..10 {
            assert_eq!(q.max_draft(100, 100), 1);
            q.observe_time(1, 2, 120.0);
        }
    }

    #[test]
    fn dflash2_drafts_even_when_a_drafted_cycle_costs_more_than_its_tokens() {
        let mut p = Bridge { max: 15, always: true }.policy(16);
        p.observe_time(0, 1, 73.0);
        for _ in 0..40 {
            assert_eq!(p.max_draft(100, 100), 15);
            p.observe_time(15, 16, 5000.0);
            p.observe(15, 15);
        }
        let mut q = Bridge { max: 15, always: false }.policy(16);
        q.observe_time(0, 1, 73.0);
        for _ in 0..4 {
            assert_eq!(q.max_draft(100, 100), 15);
            q.observe_time(15, 16, 5000.0);
            q.observe(15, 15);
        }
        assert_eq!(q.max_draft(100, 100), 0, "other model drafts still back off");
    }

    #[test]
    fn model_drafts_keep_drafting_until_acceptance_falls_below_half() {
        let mut p = SpecPolicy::for_model_drafts(2);
        p.observe(1, 0);
        assert_eq!(p.max_draft(20, 20), 1);
        for _ in 0..4 {
            p.observe(1, 0);
        }
        // rate 0.875^5 = 0.51: still drafting; the sixth miss takes it to 0.45
        assert_eq!(p.max_draft(20, 20), 1);
        p.observe(1, 0);
        assert_eq!(p.max_draft(20, 20), 0);
        assert_eq!(p.max_draft(20, 20), 0);
        assert_eq!(p.max_draft(20, 20), 1);
    }
    #[test]
    fn long_lookup_chains_without_padding() {
        let mut d = LongLookup;
        let Draft::Tokens(t) = d.draft(&[7, 1, 2, 3, 4, 9, 1, 2, 3, 4], 10) else { panic!() };
        assert_eq!(t, vec![9, 1, 2, 3, 4, 9, 1, 2, 3, 4]);
        let Draft::Tokens(t) = d.draft(&[1, 2, 3, 5, 1, 2, 3], 10) else { panic!() };
        assert!(t.is_empty(), "three-token matches do not start a long draft");
    }
    #[test]
    fn long_policy_drops_short_drafts_and_cools_down() {
        let mut p = LongPolicy::new(16, 64);
        assert_eq!(p.min_draft(), 15);
        assert_eq!(p.max_draft(100, 100), 63);
        assert_eq!(p.max_draft(10, 100), 0);
        p.observe(63, 40);
        assert_eq!(p.max_draft(100, 100), 31);
        p.observe(31, 31);
        assert_eq!(p.max_draft(100, 100), 63);
        p.observe(63, 3);
        for _ in 0..8 {
            assert_eq!(p.max_draft(100, 100), 0);
        }
        assert_eq!(p.max_draft(100, 100), 15);
        p.observe(15, 0);
        for _ in 0..16 {
            assert_eq!(p.max_draft(100, 100), 0);
        }
        assert_eq!(p.max_draft(100, 100), 15);
    }
}
