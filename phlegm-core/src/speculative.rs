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
}

impl std::str::FromStr for SpeculativeMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "lookup" => Ok(Self::Lookup),
            "mtp" => Ok(Self::Mtp),
            _ => Err("speculative must be off, auto, lookup or mtp".into()),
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
}

pub struct NoneDrafter;
impl Drafter for NoneDrafter {
    fn draft(&mut self, _: &[u32], _: usize) -> Draft {
        Draft::Tokens(Vec::new())
    }
}

pub struct Bridge {
    pub max: usize,
}
impl Drafter for Bridge {
    fn draft(&mut self, _: &[u32], max: usize) -> Draft {
        Draft::Bridge(max.min(self.max))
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
}

/// Bounded per-request backoff: halve the budget after a rejection; after a
/// completely rejected draft, run two width-one cycles before probing again.
pub struct SpecPolicy {
    ceiling: usize,
    budget: usize,
    cooldown: usize,
}
impl SpecPolicy {
    pub fn new(width: usize) -> Self {
        let ceiling = width.saturating_sub(1);
        Self {
            ceiling,
            budget: ceiling,
            cooldown: 0,
        }
    }
}
impl DraftPolicy for SpecPolicy {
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
        if accepted < drafted {
            self.budget = (self.budget / 2).max(1).min(self.ceiling);
            if accepted == 0 {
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
