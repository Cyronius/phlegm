//! Resident adapter for Phlegm's in-tree C++ engine. Timings originate in the
//! child process, not in its JSON transport.
mod turbo;
pub(crate) mod speculation;

use super::{is_hex, BenchBackend, ModelInfo, RuntimeInfo, Sample};
use crate::backend::{Backend, GenParams};
use crate::npu_lock::NpuLock;
use crate::vision::{image_runs, ImageRun, VisionConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::Duration,
};

pub const BACKEND_NAME: &str = "openflowlm-cpp-reference";
const BRIDGE_SOURCE: &[u8] = include_bytes!("../../../benchmarks/reference/bridge.cpp");
pub const ENGINE_TREE_SHA256: &str = env!("PHLEGM_ENGINE_TREE_SHA256");
/// Rows a protocol 2 verify pass may carry: the emitted token plus up to 15 drafts.
pub const MAX_VERIFY_WIDTH: u64 = 16;
/// A reply's logits: up to MAX_VERIFY_WIDTH rows of a vocabulary of up to 512Ki tokens, or an Inkling 2 long
/// verify pass of up to 64 rows of its 200,058-token vocabulary (51.2 MB).
const MAX_LOGIT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceInfo {
    pub engine: String,
    pub source_commit: String,
    pub source_dirty: bool,
    pub source_tree_sha256: String,
    /// Absent for legacy per-family bridges built outside this repository (P1 stopgap).
    pub engine_tree_sha256: Option<String>,
    pub release_tag: Option<String>,
    pub xrt_rpath: Option<String>,
    #[serde(default)]
    pub compiler_version: String,
    pub binary_sha256: String,
    pub compiler_flags: String,
    pub prefill_route: String,
    pub prefill_mode: String,
    pub decode_route: String,
    pub npu_power_mode: String,
    pub environment: BTreeMap<String, String>,
    pub weights_file: String,
    pub model_config_sha256: Option<String>,
}

/// `accurate` is the lean prefill route by what it buys (OPEN-PREFILL-MODE); reports record `lean`.
fn canonical_prefill_mode(mode: &str) -> String {
    if mode == "accurate" {
        "lean".into()
    } else {
        mode.into()
    }
}

impl ReferenceInfo {
    pub fn validate(&self) -> Result<(), String> {
        if self.engine != BACKEND_NAME
            || !is_hex(&self.source_commit, 40)
            || !is_hex(&self.source_tree_sha256, 64)
            || self.engine_tree_sha256.as_deref().is_some_and(|h| h != ENGINE_TREE_SHA256)
            || !is_hex(&self.binary_sha256, 64)
            || self.compiler_flags.trim().is_empty()
            || !["sequential", "gemm-block", "layer-major"].contains(&self.prefill_route.as_str())
            || !["fast", "lean"].contains(&self.prefill_mode.as_str())
            || self.decode_route != "npu"
            || self.npu_power_mode.trim().is_empty()
            || !["model.gguf", "model.q4nx"].contains(&self.weights_file.as_str())
            || self.environment.get("OMP_WAIT_POLICY").map(String::as_str) != Some("PASSIVE")
            || self
                .model_config_sha256
                .as_ref()
                .is_some_and(|s| !is_hex(s, 64))
        {
            return Err("incomplete or unsupported C++ reference-engine provenance".into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BuildInfo {
    protocol: u32,
    engine: String,
    source_commit: String,
    source_dirty: bool,
    source_tree_sha256: String,
    #[serde(default)]
    engine_tree_sha256: Option<String>,
    #[serde(default)]
    release_tag: Option<String>,
    #[serde(default)]
    xrt_rpath: Option<String>,
    #[serde(default)]
    compiler_version: String,
    adapter_sha256: String,
    binary_sha256: String,
    compiler_flags: String,
    source_files: BTreeMap<String, String>,
}

pub struct ReferenceOptions {
    pub bridge: PathBuf,
    pub model_dir: PathBuf,
    pub kernel_dir: PathBuf,
    pub model_id: String,
    pub model_revision: String,
    pub quantization: String,
    pub driver_version: String,
    pub context_capacity: usize,
    pub prefill_route: String,
    pub prefill_mode: String,
    pub threads: usize,
    pub xrt_smi: PathBuf,
    pub request_timeout: Duration,
    pub dispatch_timeout_ms: u32,
}

pub fn hash_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn manifest_hash(files: &BTreeMap<String, String>) -> String {
    let mut hash = Sha256::new();
    for (name, digest) in files {
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(digest.as_bytes());
        hash.update(b"\n");
    }
    format!("{:x}", hash.finalize())
}

fn build_info(bridge: &Path) -> Result<BuildInfo, String> {
    let path = bridge.with_extension("build.json");
    let data = fs::read(&path)
        .map_err(|e| format!("{}: {e}; build the reference bridge first", path.display()))?;
    if data.len() > 8_000_000 {
        return Err("reference build metadata exceeds 8 MB".into());
    }
    let build: BuildInfo =
        serde_json::from_slice(&data).map_err(|e| format!("reference build metadata: {e}"))?;
    // A bridge built from this repository must match its engine tree. Legacy per-family bridges
    // (no engine_tree_sha256) stay accepted until P1 S4-S7 fold their families in.
    if build.engine_tree_sha256.as_deref().is_some_and(|h| h != ENGINE_TREE_SHA256) {
        return Err("reference bridge engine_tree_sha256 differs from this Phlegm build; rebuild the bridge".into());
    }
    if !matches!(build.protocol, 1 | 2)
        || build.engine != BACKEND_NAME
        || !is_hex(&build.source_commit, 40)
        || build.compiler_flags.trim().is_empty()
        || build.source_files.values().any(|s| !is_hex(s, 64))
        || build.source_files.get("bridge/bridge.cpp") != Some(&build.adapter_sha256)
        || manifest_hash(&build.source_files) != build.source_tree_sha256
        || format!("{:x}", Sha256::digest(BRIDGE_SOURCE)) != build.adapter_sha256
        || hash_file(bridge)? != build.binary_sha256
    {
        return Err("reference bridge provenance does not match this Phlegm build or its binary; rebuild the bridge".into());
    }
    Ok(build)
}

fn add_kernel_files(
    value: &Value,
    root: &Path,
    files: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let mut names = Vec::new();
    if let Some(contexts) = value.get("contexts").and_then(Value::as_object) {
        for path in contexts.values() {
            names.push(path.as_str().ok_or("invalid kernel context path")?);
        }
    }
    if let Some(kernels) = value.get("kernels").and_then(Value::as_object) {
        for kernel in kernels.values() {
            names.push(
                kernel
                    .get("insts")
                    .and_then(Value::as_str)
                    .ok_or("missing instruction path")?,
            );
        }
    }
    for name in names {
        let path = root
            .join(name)
            .canonicalize()
            .map_err(|e| format!("kernel artifact {name}: {e}"))?;
        if !path.starts_with(root) {
            return Err("kernel artifact path escapes the kernel directory".into());
        }
        files.insert(name.replace('\\', "/"), hash_file(&path)?);
    }
    if let Some(gguf) = value.get("gguf") {
        add_kernel_files(gguf, root, files)?;
    }
    Ok(())
}

pub fn kernel_hash(root: &Path) -> Result<String, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let path = root.join("manifest.json");
    let value: Value = serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let mut files = BTreeMap::from([("manifest.json".into(), hash_file(&path)?)]);
    add_kernel_files(&value, &root, &mut files)?;
    if files.len() < 2 {
        return Err("kernel manifest names no artifacts".into());
    }
    Ok(manifest_hash(&files))
}

fn power_mode(tool: &Path) -> Result<String, String> {
    let output = Command::new(tool)
        .args(["examine", "-r", "platform", "--batch"])
        .output()
        .map_err(|e| format!("reading NPU power mode: {e}"))?;
    if !output.status.success() {
        return Err("xrt-smi could not read NPU power mode".into());
    }
    parse_power_mode(&String::from_utf8_lossy(&output.stdout))
}

fn parse_power_mode(report: &str) -> Result<String, String> {
    report
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim().eq_ignore_ascii_case("Power Mode") && !value.trim().is_empty())
                .then(|| value.trim().to_owned())
        })
        .ok_or_else(|| "xrt-smi platform report has no power mode".into())
}

/// The bridge must not outlive phlegm. `Drop` kills it on a normal exit, but a SIGTERM or
/// SIGKILL ends phlegm without running it, and the bridge would hold the NPU until its current
/// request finished. On Linux the kernel sends it SIGKILL when the thread that spawned it ends
/// (PR_SET_PDEATHSIG), so spawn it from a thread that lives as long as the backend (`load` runs
/// on the caller's thread: main, for `run` and `serve`).
#[cfg(target_os = "linux")]
pub(crate) fn die_with_parent(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    extern "C" {
        fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int;
        fn getppid() -> std::ffi::c_int;
    }
    const PR_SET_PDEATHSIG: std::ffi::c_int = 1;
    const SIGKILL: std::ffi::c_ulong = 9;
    let parent = std::process::id() as std::ffi::c_int;
    // SAFETY: between fork and exec; prctl and getppid are async-signal-safe and allocate nothing.
    unsafe {
        command.pre_exec(move || {
            if prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The parent may have died before prctl took effect.
            if getppid() != parent {
                return Err(std::io::Error::other("phlegm exited while starting the bridge"));
            }
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn die_with_parent(_: &mut Command) {}

struct Process {
    protocol: u64,
    child: Child,
    input: ChildStdin,
    /// Each reply line, with the raw bytes that follow it when it announces
    /// `logits_f32_le_bytes` (the logits, binary32 little endian).
    replies: Receiver<Result<(Value, Vec<u8>), String>>,
    timeout: Duration,
}

impl Process {
    fn spawn(bridge: &Path, threads: usize, timeout: Duration) -> Result<Self, String> {
        let mut command = Command::new(bridge);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        // Inherited tuning/probe switches must not silently alter a measurement.
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy().to_ascii_uppercase();
            if name.starts_with("OFLM_") || name.starts_with("OMP_") {
                command.env_remove(key);
            }
        }
        command
            .env("OMP_WAIT_POLICY", "PASSIVE")
            .env("OMP_NUM_THREADS", threads.to_string());
        die_with_parent(&mut command);
        let mut child = command
            .spawn()
            .map_err(|e| format!("starting reference bridge: {e}"))?;
        let input = child.stdin.take().ok_or("missing bridge stdin")?;
        let output = child.stdout.take().ok_or("missing bridge stdout")?;
        let (sender, replies) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut line = Vec::new();
                let result = (&mut reader).take(8_000_001).read_until(b'\n', &mut line);
                let value = match result {
                    Ok(0) => Err("reference bridge exited before replying".into()),
                    Ok(_) if line.len() > 8_000_000 => Err("reference reply exceeds 8 MB".into()),
                    Ok(_) => serde_json::from_slice::<Value>(&line)
                        .map_err(|e| format!("invalid reference reply: {e}"))
                        .and_then(|value| {
                            let n = value.get("logits_f32_le_bytes").and_then(Value::as_u64).unwrap_or(0);
                            if n > MAX_LOGIT_BYTES {
                                return Err(format!("reference logits exceed {MAX_LOGIT_BYTES} bytes"));
                            }
                            let mut payload = vec![0u8; n as usize];
                            reader
                                .read_exact(&mut payload)
                                .map_err(|e| format!("reading reference logits: {e}"))?;
                            Ok((value, payload))
                        }),
                    Err(e) => Err(format!("reading reference reply: {e}")),
                };
                let failed = value.is_err();
                if sender.send(value).is_err() || failed {
                    break;
                }
            }
        });
        let mut process = Self {
            protocol: 0,
            child,
            input,
            replies,
            timeout,
        };
        let hello = process.receive()?;
        process.protocol = hello.get("protocol").and_then(Value::as_u64).unwrap_or(0);
        if !matches!(process.protocol, 1 | 2)
            || hello.get("engine").and_then(Value::as_str) != Some(BACKEND_NAME)
        {
            return Err("unsupported reference bridge protocol".into());
        }
        Ok(process)
    }

    fn receive(&mut self) -> Result<Value, String> {
        self.receive_with_payload().map(|(value, _)| value)
    }

    /// The timeout bounds silence: a `{"progress":true}` line from a long prefill restarts it.
    fn receive_with_payload(&mut self) -> Result<(Value, Vec<u8>), String> {
        let (value, payload) = loop {
            let (value, payload) = self
                .replies
                .recv_timeout(self.timeout)
                .map_err(|e| format!("reference bridge reply failed or timed out: {e}"))??;
            if value.get("progress").and_then(Value::as_bool) != Some(true) {
                break (value, payload);
            }
        };
        if value.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("reference bridge failed")
                .to_owned());
        }
        Ok((value, payload))
    }

    fn request(&mut self, value: Value) -> Result<Value, String> {
        self.request_with_payload(value).map(|(value, _)| value)
    }

    fn request_with_payload(&mut self, value: Value) -> Result<(Value, Vec<u8>), String> {
        self.request_with_bytes(value, &[])
    }

    /// A request line followed by raw bytes (SERVER-IMAGE-INPUT: `pixels_bytes` of RGB8 images),
    /// then the reply with its payload.
    fn request_with_bytes(&mut self, value: Value, bytes: &[&[u8]]) -> Result<(Value, Vec<u8>), String> {
        serde_json::to_writer(&mut self.input, &value).map_err(|e| e.to_string())?;
        let mut write = || -> std::io::Result<()> {
            self.input.write_all(b"\n")?;
            for b in bytes {
                self.input.write_all(b)?;
            }
            self.input.flush()
        };
        write().map_err(|e| format!("writing reference request: {e}"))?;
        self.receive_with_payload()
    }

    fn request_with_input(&mut self, value: Value, data: &[u8]) -> Result<(Value, Vec<u8>), String> {
        self.request_with_bytes(value, &[data])
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // Also handles timeouts/device failures; never wait indefinitely for a
        // hung driver's graceful shutdown. The child owns every XRT handle.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct ReferenceBackend {
    process: Process,
    model: ModelInfo,
    runtime: RuntimeInfo,
    tokenizer: tokenizers::Tokenizer,
    tokenizer_path: PathBuf,
    options: ReferenceOptions,
    _lock: NpuLock,
}

impl ReferenceBackend {
    pub fn load(mut options: ReferenceOptions) -> Result<Self, String> {
        options.prefill_mode = canonical_prefill_mode(&options.prefill_mode);
        if options.threads == 0
            || options.request_timeout.is_zero()
            || options.dispatch_timeout_ms == 0
            || !["auto", "sequential", "block"].contains(&options.prefill_route.as_str())
            || !["fast", "lean"].contains(&options.prefill_mode.as_str())
        {
            return Err("invalid reference-engine settings".into());
        }
        let build = build_info(&options.bridge)?;
        crate::gguf::preflight_direct_route(&options.model_dir, &options.kernel_dir)?;
        let weight_name = if options.model_dir.join("model.q4nx").is_file() {
            "model.q4nx"
        } else {
            "model.gguf"
        };
        let weights_path = options.model_dir.join(weight_name);
        let tokenizer_path = tokenizer_source(&options.model_dir, weight_name)?;
        let native_tokenizer = tokenizer_path == weights_path;
        let tokenizer = if native_tokenizer {
            crate::tokenizer::load_gguf_encoder(&weights_path)?
        } else {
            tokenizers::Tokenizer::from_file(&tokenizer_path).map_err(|e| e.to_string())?
        };
        eprintln!("Hashing model, tokenizer, and kernels (outside benchmark timers)...");
        let weights_sha256 = hash_file(&weights_path)?;
        // The whole GGUF is the source for both weights and the embedded tokenizer.
        let tokenizer_sha256 = if native_tokenizer {
            weights_sha256.clone()
        } else {
            hash_file(&tokenizer_path)?
        };
        let model = ModelInfo {
            id: options.model_id.clone(),
            revision: options.model_revision.clone(),
            quantization: options.quantization.clone(),
            weights_sha256,
            tokenizer_sha256,
        };
        let kernels = kernel_hash(&options.kernel_dir)?;
        let model_config_sha256 = optional_hash(&options.model_dir.join("config.json"))?;
        let initial_power = power_mode(&options.xrt_smi)?;
        let lock = NpuLock::acquire("phlegm bench reference")?;
        let mut process =
            Process::spawn(&options.bridge, options.threads, options.request_timeout)?;
        let hello = process.request(json!({"command":"init", "model_dir":options.model_dir,
            "kernel_dir":options.kernel_dir, "max_ctx":options.context_capacity,
            "dispatch_timeout_ms":options.dispatch_timeout_ms, "prefill_route":options.prefill_route,
            "prefill_mode":options.prefill_mode, "speculative":"off"}))?;
        if hello.get("weights_file").and_then(Value::as_str) != Some(weight_name)
            || hello.get("context_capacity").and_then(Value::as_u64)
                != Some(options.context_capacity as u64)
        {
            return Err(
                "reference engine loaded different weights or context capacity than requested"
                    .into(),
            );
        }
        let reference = ReferenceInfo {
            engine: BACKEND_NAME.into(),
            source_commit: build.source_commit,
            source_dirty: build.source_dirty,
            source_tree_sha256: build.source_tree_sha256,
            engine_tree_sha256: build.engine_tree_sha256,
            release_tag: build.release_tag,
            xrt_rpath: build.xrt_rpath,
            compiler_version: build.compiler_version,
            binary_sha256: build.binary_sha256,
            compiler_flags: build.compiler_flags,
            prefill_route: hello
                .get("prefill_route")
                .and_then(Value::as_str)
                .ok_or("missing prefill route")?
                .into(),
            prefill_mode: options.prefill_mode.clone(),
            decode_route: "npu".into(),
            npu_power_mode: initial_power,
            environment: BTreeMap::from([
                ("OMP_WAIT_POLICY".into(), "PASSIVE".into()),
                ("OMP_NUM_THREADS".into(), options.threads.to_string()),
            ]),
            weights_file: weight_name.into(),
            model_config_sha256,
        };
        reference.validate()?;
        let runtime = RuntimeInfo {
            backend: BACKEND_NAME.into(),
            device_kind: super::DeviceKind::Npu,
            device: hello
                .get("device")
                .and_then(Value::as_str)
                .ok_or("missing device name")?
                .into(),
            driver_version: options.driver_version.clone(),
            kernel_sha256: kernels,
            context_capacity: options.context_capacity,
            reference: Some(reference),
        };
        Ok(Self {
            process,
            model,
            runtime,
            tokenizer,
            tokenizer_path,
            options,
            _lock: lock,
        })
    }

    pub fn finish(&mut self) -> Result<(), String> {
        self.process.request(json!({"command":"quit"}))?;
        let weights = self
            .runtime
            .reference
            .as_ref()
            .ok_or("missing reference provenance")?;
        let weights_path = self.options.model_dir.join(&weights.weights_file);
        if hash_file(&weights_path)? != self.model.weights_sha256
            || tokenizer_source(&self.options.model_dir, &weights.weights_file)? != self.tokenizer_path
            || (self.tokenizer_path != weights_path
                && hash_file(&self.tokenizer_path)? != self.model.tokenizer_sha256)
            || kernel_hash(&self.options.kernel_dir)? != self.runtime.kernel_sha256
            || optional_hash(&self.options.model_dir.join("config.json"))?
                != weights.model_config_sha256
        {
            return Err(
                "model, tokenizer, or kernels changed during the run; discard results".into(),
            );
        }
        Ok(())
    }

    fn check_power(&self) -> Result<(), String> {
        self._lock.ensure_held()?;
        let current = power_mode(&self.options.xrt_smi)?;
        if self.runtime.reference.as_ref().map(|r| &r.npu_power_mode) != Some(&current) {
            return Err("NPU power mode changed during the benchmark; discard this run".into());
        }
        Ok(())
    }
}

fn tokenizer_source(dir: &Path, weights_file: &str) -> Result<PathBuf, String> {
    let json = dir.join("tokenizer.json");
    if weights_file == "model.gguf" && !json.try_exists().map_err(|e| e.to_string())? {
        Ok(dir.join(weights_file))
    } else {
        Ok(json)
    }
}

fn optional_hash(path: &Path) -> Result<Option<String>, String> {
    if path.is_file() {
        hash_file(path).map(Some)
    } else {
        Ok(None)
    }
}

fn token(reply: Value) -> Result<u32, String> {
    reply
        .get("token")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| "missing output token".into())
}

fn trial_reply(reply: Value, prompt: usize, outputs: usize) -> Result<Sample, String> {
    if reply.get("prompt_tokens").and_then(Value::as_u64) != Some(prompt as u64)
        || reply.get("output_tokens").and_then(Value::as_u64) != Some(outputs as u64)
        || reply.get("decode_steps").and_then(Value::as_u64) != Some((outputs - 1) as u64)
    {
        return Err("reference engine returned incomplete token counts".into());
    }
    let sample: Sample =
        serde_json::from_value(reply.get("sample").cloned().ok_or("missing timings")?)
            .map_err(|e| e.to_string())?;
    if sample.decode_token_ms.len() != outputs - 1
        || sample.prefill_ms <= 0.0
        || sample.decode_ms <= 0.0
        || sample
            .decode_token_ms
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err("invalid reference-engine timings".into());
    }
    Ok(sample)
}

impl BenchBackend for ReferenceBackend {
    fn model_info(&self) -> Result<ModelInfo, String> {
        Ok(self.model.clone())
    }
    fn runtime_info(&self) -> Result<RuntimeInfo, String> {
        Ok(self.runtime.clone())
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| e.to_string())
    }
    fn reset(&mut self) -> Result<(), String> {
        self.process.request(json!({"command":"reset"}))?;
        Ok(())
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<u32, String> {
        token(
            self.process
                .request(json!({"command":"prefill", "prompt":prompt}))?,
        )
    }
    fn decode(&mut self, previous_token: u32) -> Result<u32, String> {
        token(
            self.process
                .request(json!({"command":"decode", "token":previous_token}))?,
        )
    }
    fn measure_trial(&mut self, prompt: &[u32], output_tokens: usize) -> Result<Sample, String> {
        if !(2..=4096).contains(&output_tokens) {
            return Err("invalid output count".into());
        }
        self.check_power()?;
        eprintln!(
            "Reference trial: {} input tokens, {} output tokens",
            prompt.len(),
            output_tokens
        );
        let result = trial_reply(
            self.process
                .request(json!({"command":"trial", "prompt":prompt,
            "output_tokens":output_tokens}))?,
            prompt.len(),
            output_tokens,
        )?;
        self.check_power()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the compiled C++ reference bridge; no NPU model is loaded"]
    fn compiled_bridge_handshake_and_provenance() {
        let bridge = PathBuf::from(
            std::env::var_os("PHLEGM_REFERENCE_BRIDGE").expect("set PHLEGM_REFERENCE_BRIDGE"),
        );
        build_info(&bridge).unwrap();
        let mut process = Process::spawn(&bridge, 2, Duration::from_secs(10)).unwrap();
        process.request(json!({"command":"quit"})).unwrap();
        let mut process = Process::spawn(&bridge, 2, Duration::from_secs(10)).unwrap();
        assert!(process
            .request(json!({"command":"trial", "prompt":[1], "output_tokens":2}))
            .unwrap_err()
            .contains("init is required"));
    }

    #[test]
    #[ignore = "requires the compiled bridge, local model/kernels and an available NPU; exports no benchmark"]
    fn reference_model_smoke() {
        let path =
            |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
        let options = ReferenceOptions {
            bridge: path("PHLEGM_REFERENCE_BRIDGE"),
            model_dir: path("PHLEGM_REFERENCE_MODEL"),
            kernel_dir: path("PHLEGM_REFERENCE_KERNELS"),
            model_id: "smoke-check-only".into(),
            model_revision: "smoke-check-only".into(),
            quantization: "smoke-check-only".into(),
            driver_version: "smoke-check-only".into(),
            context_capacity: 64,
            prefill_route: "auto".into(),
            prefill_mode: "fast".into(),
            threads: 2,
            xrt_smi: PathBuf::from("C:/Windows/System32/AMD/xrt-smi.exe"),
            request_timeout: Duration::from_secs(300),
            dispatch_timeout_ms: 60000,
        };
        let mut backend = ReferenceBackend::load(options).unwrap();
        let ids = backend.encode("A short test prompt.").unwrap();
        assert!(!ids.is_empty() && ids.len() < 32);
        backend.reset().unwrap();
        let first = backend.prefill(&ids).unwrap();
        let sample = backend.measure_trial(&ids, 8).unwrap();
        assert_eq!(sample.decode_token_ms.len(), 7);
        backend.reset().unwrap();
        assert_eq!(backend.prefill(&ids).unwrap(), first);
        backend.finish().unwrap();
    }

    #[test]
    fn reference_trial_checks_exact_counts_and_keeps_engine_timings() {
        let reply = json!({"prompt_tokens":512,"output_tokens":4,"decode_steps":3,
            "sample":{"prefill_ms":123.0,"decode_ms":9.0,"decode_token_ms":[2.0,3.0,4.0]}});
        let sample = trial_reply(reply.clone(), 512, 4).unwrap();
        assert_eq!(sample.prefill_ms, 123.0);
        assert_eq!(sample.decode_ms, 9.0);
        assert!(trial_reply(reply.clone(), 1024, 4).is_err());
        assert!(trial_reply(reply, 512, 128).is_err());
    }

    #[test]
    fn accurate_is_the_lean_prefill_mode() {
        assert_eq!(canonical_prefill_mode("accurate"), "lean");
        assert_eq!(canonical_prefill_mode("lean"), "lean");
        assert_eq!(canonical_prefill_mode("fast"), "fast");
        assert_eq!(canonical_prefill_mode("other"), "other");
    }

    #[test]
    fn power_mode_parser_requires_an_explicit_mode() {
        assert_eq!(
            parse_power_mode("Platform\n  Power Mode : Turbo\n").unwrap(),
            "Turbo"
        );
        assert!(parse_power_mode("Power Mode : \n").is_err());
        assert!(parse_power_mode("Platform unavailable").is_err());
    }

    #[test]
    fn sha256_uses_standard_vectors_and_manifest_order_is_stable() {
        assert_eq!(
            format!("{:x}", Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let a = BTreeMap::from([("b".into(), "2".into()), ("a".into(), "1".into())]);
        assert_eq!(
            manifest_hash(&a),
            format!("{:x}", Sha256::digest(b"a\x001\nb\x002\n"))
        );
    }

    #[test]
    fn bridge_from_a_different_engine_tree_is_rejected() {
        let dir = std::env::temp_dir().join(format!("phlegm-engine-hash-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bridge = dir.join("bridge");
        fs::write(&bridge, b"test binary").unwrap();
        let adapter = format!("{:x}", Sha256::digest(BRIDGE_SOURCE));
        let files = BTreeMap::from([("bridge/bridge.cpp".into(), adapter.clone())]);
        let mut sidecar = json!({"protocol":1, "engine":BACKEND_NAME,
            "source_commit":"0".repeat(40), "source_dirty":false,
            "source_tree_sha256":manifest_hash(&files), "engine_tree_sha256":ENGINE_TREE_SHA256,
            "adapter_sha256":adapter, "binary_sha256":hash_file(&bridge).unwrap(),
            "compiler_flags":"test", "source_files":files});
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        assert!(build_info(&bridge).is_ok());
        sidecar["engine_tree_sha256"] = json!("0".repeat(64));
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        assert!(build_info(&bridge).err().unwrap().contains("engine_tree_sha256 differs"));
        sidecar.as_object_mut().unwrap().remove("engine_tree_sha256");
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        assert!(build_info(&bridge).unwrap().engine_tree_sha256.is_none(), "legacy bridge accepted");
        fs::remove_dir_all(dir).unwrap();
    }
}

/// Bounds one reply's logits; a 64-row long verify pass of a 200K vocabulary is 51 MB.

/// Resident generation backend using the same verified C++ bridge as Phlegm Bench.
/// Rust owns sampling and the device lock; the C++ child owns XRT resources.
pub struct NpuBackend {
    verify_width: usize,
    /// (min_rows, max_rows) of the bridge's long verify passes for lookup drafts.
    long_verify: Option<(usize, usize)>,
    /// Widths of the bridge's verify passes, ascending, when it has more than one; the last is verify_width.
    verify_widths: Vec<usize>,
    draft_max: usize,
    dspark: bool,
    dflash2: bool,
    process: Process,
    context_capacity: usize,
    real_vocab: usize,
    prefill_chunk: Option<usize>,
    image_placeholder: Option<u32>,
    _lock: NpuLock,
    /// SERVER-PROMPT-REUSE: whether the model has recurrent layers (None: reuse is off, or the
    /// bridge predates it), the tokens at the bridge's positions [0, len), its mark, and the
    /// last request's reused prompt tokens.
    recurrent: Option<bool>,
    context: Vec<u32>,
    mark: Option<usize>,
    reused: usize,
    /// SERVER-IMAGE-INPUT: the bridge's image input (None: the model takes no images), and the
    /// image runs in `context` (reuse keeps an image's rows only for the same pixels).
    vision: Option<VisionConfig>,
    context_images: Vec<ImageRun>,
}

/// How a request's prompt starts on the bridge (SERVER-PROMPT-REUSE).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Start {
    Reset,
    /// The prompt extends everything the bridge holds.
    Append,
    /// Back to a position: the mark, or anywhere on a model without recurrent layers.
    Rewind(usize),
}

/// Back to the start of the image run `pos` splits, if any (SERVER-IMAGE-INPUT).
fn outside_runs(runs: &[ImageRun], pos: usize) -> usize {
    runs.iter().find(|r| r.splits(pos)).map_or(pos, |r| r.start)
}

/// The longest reuse of `context` (the bridge's tokens, with its image runs) for `prompt` (with
/// its image runs), leaving at least one token to prefill (the logits come from it). Returns the
/// start and how to get there. Image tokens are all alike, so the shared prefix also ends at the
/// first image run that differs (other pixels, or absent on one side), and no start splits a run.
fn reuse_start(
    context: &[u32],
    context_runs: &[ImageRun],
    mark: Option<usize>,
    recurrent: Option<bool>,
    prompt: &[u32],
    prompt_runs: &[ImageRun],
) -> (usize, Start) {
    let Some(recurrent) = recurrent else { return (0, Start::Reset) };
    let mut shared = context.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let same = |a: Option<&ImageRun>, b: Option<&ImageRun>| {
        matches!((a, b), (Some(a), Some(b)) if a.len == b.len && a.size == b.size && a.sha256 == b.sha256)
    };
    let starts = context_runs.iter().chain(prompt_runs).map(|r| r.start).filter(|&s| s < shared);
    if let Some(s) = starts
        .filter(|&s| !same(context_runs.iter().find(|r| r.start == s), prompt_runs.iter().find(|r| r.start == s)))
        .min()
    {
        shared = s;
    }
    shared = outside_runs(prompt_runs, outside_runs(context_runs, shared));
    let limit = outside_runs(prompt_runs, shared.min(prompt.len().saturating_sub(1)));
    let mut best = (0, Start::Reset);
    if shared == context.len() && shared == limit && shared > 0 {
        best = (shared, Start::Append);
    }
    // A mark inside an image run cannot be used: the image is sent whole or not at all.
    if let Some(m) = mark.filter(|&m| m <= limit && m > best.0 && !prompt_runs.iter().any(|r| r.splits(m))) {
        best = (m, Start::Rewind(m));
    }
    if !recurrent && limit > best.0 {
        best = (limit, Start::Rewind(limit));
    }
    best
}

pub struct NpuOptions {
    pub bridge: PathBuf,
    pub model_dir: PathBuf,
    pub kernel_dir: PathBuf,
    pub turbo: bool,
    pub context_capacity: usize,
    pub prefill_route: String,
    pub prefill_mode: String,
    pub threads: usize,
    pub request_timeout: Duration,
    pub dispatch_timeout_ms: u32,
    /// Sent in `init` so the bridge loads only the speculation parts this mode can use.
    pub speculative: crate::speculative::SpeculativeMode,
}

impl NpuBackend {
    pub fn load(options: NpuOptions) -> Result<Self, String> {
        Self::load_with_lock(options, || NpuLock::acquire("phlegm NPU"))
    }

    fn load_with_lock(mut options: NpuOptions, acquire_lock: impl FnOnce() -> Result<NpuLock, String>) -> Result<Self, String> {
        options.prefill_mode = canonical_prefill_mode(&options.prefill_mode);
        if options.threads == 0
            || options.request_timeout.is_zero()
            || options.dispatch_timeout_ms == 0
            || options.context_capacity < 2
            || !["auto", "sequential", "block"].contains(&options.prefill_route.as_str())
            || !["fast", "lean"].contains(&options.prefill_mode.as_str())
        {
            return Err("invalid NPU engine settings".into());
        }
        if options.turbo {
            options.kernel_dir = turbo::select(&options.kernel_dir, &options.prefill_route)?;
            eprintln!("phlegm: turbo enabled: experimental bfp16-hh precision, batched prefill ({})",
                      options.kernel_dir.display());
        }
        crate::gguf::preflight_direct_route(&options.model_dir, &options.kernel_dir)?;
        build_info(&options.bridge)?;
        let lock = acquire_lock()?;
        let mut process =
            Process::spawn(&options.bridge, options.threads, options.request_timeout)?;
        let hello = process.request(json!({"command":"init", "model_dir":options.model_dir,
            "kernel_dir":options.kernel_dir, "max_ctx":options.context_capacity,
            "dispatch_timeout_ms":options.dispatch_timeout_ms, "prefill_route":options.prefill_route,
            "prefill_mode":options.prefill_mode, "speculative":options.speculative, "progress":true}))?;
        if options.turbo {
            turbo::validate_loaded_route(hello.get("prefill_route").and_then(Value::as_str))?;
        }
        let context_capacity = hello
            .get("context_capacity")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("missing context capacity")?;
        let real_vocab = hello
            .get("real_vocab")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("missing real vocabulary")?;
        let prefill_chunk = hello.get("prefill_chunk").map(|value| {
            value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0)
                .ok_or("invalid NPU prefill chunk size")
        }).transpose()?;
        if context_capacity != options.context_capacity || real_vocab == 0 {
            return Err("NPU engine loaded unexpected capacity or vocabulary".into());
        }
        let reuse = std::env::var("PHLEGM_PROMPT_REUSE").map_or(true, |v| v != "0");
        let recurrent = hello
            .get("recurrent_layers")
            .and_then(Value::as_u64)
            .filter(|_| reuse)
            .map(|n| n > 0);
        let dspark = process.protocol == 2 && hello["draft"]["method"] == "dspark";
        let verify_limit = if dspark { 8 } else { MAX_VERIFY_WIDTH };
        let verify_width = if process.protocol == 2 {
            hello["verify_width"].as_u64().unwrap_or(0).min(verify_limit) as usize
        } else { 0 };
        let dflash2 = process.protocol == 2 && hello["draft"]["method"] == "dflash2";
        let draft_max = if dspark || dflash2 || hello["draft"]["method"] == "mtp" {
            hello["draft"]["max"].as_u64().unwrap_or(0).min((verify_width.saturating_sub(1)) as u64) as usize
        } else { 0 };
        if dspark && (draft_max == 0 || recurrent.is_some()) {
            return Err("invalid DSpark bridge capabilities".into());
        }
        let long_verify = (process.protocol == 2 && !dspark && draft_max == 0 && verify_width > 0)
            .then(|| Some((hello["long_verify"]["min_rows"].as_u64()?, hello["long_verify"]["max_rows"].as_u64()?)))
            .flatten()
            .map(|(min, max)| (min as usize, max.min(256) as usize))
            .filter(|&(min, max)| min >= 2 && min <= max && max >= verify_width
                && (max * real_vocab * 4) as u64 <= MAX_LOGIT_BYTES);
        let verify_widths: Vec<usize> = (process.protocol == 2 && !dspark && draft_max == 0 && long_verify.is_none())
            .then(|| hello["verify_widths"].as_array().cloned())
            .flatten()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|w| w as usize).collect())
            .filter(|w: &Vec<usize>| w.len() > 1 && w.windows(2).all(|p| p[0] < p[1]) && w[0] >= 2
                && w.last() == Some(&verify_width))
            .unwrap_or_default();
        Ok(Self {
            verify_width,
            long_verify,
            verify_widths,
            draft_max,
            dspark,
            dflash2,
            process,
            context_capacity,
            real_vocab,
            prefill_chunk,
            image_placeholder: hello.get("image_placeholder").and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok()).filter(|&n| (n as usize) < real_vocab),
            _lock: lock,
            recurrent,
            context: Vec::new(),
            mark: None,
            reused: 0,
            vision: VisionConfig::from_init(hello.get("vision"))?,
            context_images: Vec::new(),
        })
    }

    fn logits(&mut self, command: Value) -> Result<Vec<f32>, String> {
        let (_, bytes) = self.process.request_with_payload(command)?;
        self.logits_of(&bytes)
    }

    fn logits_of(&self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        if bytes.len() != self.real_vocab * 4 {
            return Err(format!(
                "NPU engine returned {} logit bytes, expected {}",
                bytes.len(),
                self.real_vocab * 4
            ));
        }
        bytes
            .chunks_exact(4)
            .map(|chunk| {
                let f = f32::from_le_bytes(chunk.try_into().unwrap());
                if !f.is_finite() {
                    return Err("nonfinite logit".into());
                }
                Ok(f)
            })
            .collect()
    }
}

impl NpuBackend {
    fn wants_dspark(&self, params: &GenParams) -> bool {
        self.dspark && params.speculative == crate::speculative::SpeculativeMode::Auto && params.max_tokens > 1
    }

    fn reset_for_generation(&mut self, dspark: bool) -> Result<(), String> {
        let mut reset = json!({"command":"reset"});
        if dspark { reset["dspark"] = json!(true); }
        self.process.request(reset)?;
        Ok(())
    }

    fn generate_with_drafter(
        &mut self,
        prompt_ids: &[u32],
        params: &mut GenParams,
        on_token: &mut dyn FnMut(crate::backend::TokenEvent<'_>) -> std::ops::ControlFlow<()>,
        drafter: Option<Box<dyn crate::speculative::Drafter>>,
    ) -> Result<(), String> {
        self._lock.ensure_held()?;
        if prompt_ids.is_empty()
            || params.max_tokens == 0
            || prompt_ids
                .len()
                .checked_add(params.max_tokens - 1)
                .is_none_or(|n| n > self.context_capacity)
            || prompt_ids.iter().any(|&id| id as usize >= self.real_vocab)
        {
            return Err("prompt or output count exceeds the NPU model's context/vocabulary".into());
        }
        let runs = image_runs(prompt_ids, &params.images, self.vision.as_ref())?;
        // Until this request's prefill succeeds the bridge's context is unknown: a failed
        // request leaves nothing to reuse.
        let context = std::mem::take(&mut self.context);
        let context_images = std::mem::take(&mut self.context_images);
        let old_mark = self.mark.take();
        self.reused = 0;
        let (start, how) = reuse_start(&context, &context_images, old_mark, self.recurrent, prompt_ids, &runs);
        let kept_mark = match how {
            Start::Reset => {
                self.reset_for_generation(self.wants_dspark(params))?;
                None
            }
            Start::Append => old_mark,
            Start::Rewind(pos) => {
                self.process.request(json!({"command":"rewind", "pos":pos}))?;
                old_mark.filter(|&m| m <= pos)
            }
        };
        // A model with recurrent layers saves their state at the conversation's end (or the
        // prompt's), where the next turn's prompt will part from this one.
        // The mark never splits an image run (SERVER-IMAGE-INPUT).
        let want_mark = (self.recurrent == Some(true)).then(|| {
            params.reuse_mark.map(|k| outside_runs(&runs, k))
                .filter(|&k| k > start && k <= prompt_ids.len()).unwrap_or(prompt_ids.len())
        });
        let mut sent = start;
        if let Some(chunk) = self.prefill_chunk.filter(|_| want_mark.is_none()) {
            // Give each bridge block its own timeout and compute the head only
            // after the last part of the prompt.
            while prompt_ids.len() - sent > chunk {
                let end = sent + chunk;
                let ack = self.process.request(json!({"command":"prefill_chunk", "prompt":&prompt_ids[sent..end]}))?;
                if ack.get("position").and_then(Value::as_u64) != Some(end as u64) {
                    return Err("NPU engine acknowledged an unexpected prefill position".into());
                }
                sent = end;
            }
        }
        let mut prefill = json!({"command":"prefill_logits", "prompt":&prompt_ids[sent..]});
        if let Some(k) = want_mark {
            prefill["mark"] = json!(k);
        }
        // Images whose runs are in the reused part are already on the bridge.
        let sent: Vec<&crate::vision::PromptImage> =
            runs.iter().filter(|r| r.start >= start).map(|r| &params.images[r.image]).collect();
        if !sent.is_empty() {
            let dimensions: Vec<_> = sent.iter().map(|i| {
                let mut media = json!({"width":i.width, "height":i.height});
                if let Some(n) = i.frame_count {
                    media["frames"] = json!(n);
                }
                media
            }).collect();
            prefill["images"] = json!(dimensions);
            prefill["pixels_bytes"] = json!(sent.iter().map(|i| i.rgb.len()).sum::<usize>());
        }
        let pixels: Vec<&[u8]> = sent.iter().map(|i| i.rgb.as_slice()).collect();
        let (reply, bytes) = self.process.request_with_bytes(prefill, &pixels)?;
        let logits = self.logits_of(&bytes)?;
        self.mark = match want_mark {
            Some(_) => Some(
                reply
                    .get("mark")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&m| m >= start && m <= prompt_ids.len())
                    .ok_or("NPU engine returned no mark")?,
            ),
            None => kept_mark,
        };
        self.context = prompt_ids.to_vec();
        self.context_images = runs;
        self.reused = start;
        if self.recurrent.is_some() {
            eprintln!("phlegm: prompt {} tokens, {} reused", prompt_ids.len(), start);
        }
        if let Some(mut drafter) = drafter {
            return self.generate_speculative(prompt_ids, params, on_token, logits, drafter.as_mut());
        }
        self.sample_logits(logits, prompt_ids, params, on_token, true)
    }

    fn sample_logits(
        &mut self, mut logits: Vec<f32>, prompt_ids: &[u32], params: &mut GenParams,
        on_token: &mut dyn FnMut(crate::backend::TokenEvent<'_>) -> std::ops::ControlFlow<()>,
        reuse_context: bool,
    ) -> Result<(), String> {
        let mut history: Vec<i64> = prompt_ids.iter().map(|&id| i64::from(id)).collect();
        for index in 0..params.max_tokens {
            let next = params.sampler.try_sample(&logits, &history)? as u32;
            if params.stop_ids.contains(&next) {
                break;
            }
            if on_token(crate::backend::TokenEvent { id: next, logits: Some(&logits) }).is_break() { break; }
            history.push(i64::from(next));
            if index + 1 < params.max_tokens {
                let context = std::mem::take(&mut self.context);
                logits = self.logits(json!({"command":"decode_logits", "token":next}))?;
                if reuse_context {
                    self.context = context;
                    self.context.push(next);
                }
            }
        }
        Ok(())
    }

    fn prefill_with_images(
        &mut self, prompt: &[u32], images: &[crate::backend::PromptImage], budget: usize, dspark: bool,
    ) -> Result<Vec<f32>, String> {
        self._lock.ensure_held()?;
        let placeholder = self.image_placeholder.ok_or("this NPU model does not accept images")?;
        let chunk = self.prefill_chunk.ok_or("image prefill requires a chunk size")?;
        if prompt.is_empty() || budget == 0 || prompt.len().checked_add(budget - 1).is_none_or(|n| n > self.context_capacity)
            || prompt.iter().any(|&id| id as usize >= self.real_vocab) {
            return Err("prompt or output count exceeds the NPU model's context/vocabulary".into());
        }
        let mut previous_end = 0;
        for image in images {
            if !(40..=4096).contains(&image.width) || !(40..=4096).contains(&image.height)
                || image.rgb.len() != 3 * image.width * image.height || image.position < previous_end {
                return Err("invalid image span".into());
            }
            previous_end = image.position.checked_add(image.rows()).ok_or("image span overflow")?;
            if !prompt.get(image.position..previous_end).is_some_and(|span| span.iter().all(|&id| id == placeholder)) {
                return Err("image span does not match the prompt".into());
            }
        }
        // Image bytes are absent from the token cache key. A media request starts fresh and
        // leaves no reusable token prefix for the next request.
        self.context.clear();
        self.mark = None;
        self.reused = 0;
        self.reset_for_generation(dspark)?;
        let mut sent = 0;
        for image in images {
            while sent < image.position {
                let end = (sent + chunk).min(image.position);
                let ack = self.process.request(json!({"command":"prefill_chunk", "prompt":&prompt[sent..end]}))?;
                check_position(&ack, end)?;
                sent = end;
            }
            let (ready, _) = self.process.request_with_input(json!({"command":"encode_image", "width":image.width,
                 "height":image.height}), &image.rgb)?;
            let image_rows = image.rows();
            if ready.get("image_rows").and_then(Value::as_u64) != Some(image_rows as u64) {
                return Err("NPU engine reported an unexpected image length".into());
            }
            let image_end = sent + image_rows;
            while sent < image_end {
                let end = (sent + chunk).min(image_end);
                let want = end == prompt.len();
                let (ack, bytes) = self.process.request_with_payload(json!({"command":"prefill_image_chunk",
                     "rows": end - sent, "want_logits":want}))?;
                check_position(&ack, end)?;
                if want { return self.logits_of(&bytes); }
                sent = end;
            }
        }
        while prompt.len() - sent > chunk {
            let end = sent + chunk;
            let ack = self.process.request(json!({"command":"prefill_chunk", "prompt":&prompt[sent..end]}))?;
            check_position(&ack, end)?;
            sent = end;
        }
        self.logits(json!({"command":"prefill_logits", "prompt":&prompt[sent..]}))
    }
}

fn check_position(ack: &Value, position: usize) -> Result<(), String> {
    if ack.get("position").and_then(Value::as_u64) == Some(position as u64) { Ok(()) }
    else { Err("NPU engine acknowledged an unexpected prefill position".into()) }
}

impl Backend for NpuBackend {
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        params: &mut GenParams,
        on_token: &mut dyn FnMut(crate::backend::TokenEvent<'_>) -> std::ops::ControlFlow<()>,
    ) -> Result<(), String> {
        let drafter = self.drafter(params.speculative)?;
        self.generate_with_drafter(prompt_ids, params, on_token, drafter)
    }

    fn image_placeholder(&self) -> Option<u32> {
        self.image_placeholder
    }

    fn generate_with_images(
        &mut self, prompt: &[u32], images: &[crate::backend::PromptImage], params: &mut GenParams,
        on_token: &mut dyn FnMut(crate::backend::TokenEvent<'_>) -> std::ops::ControlFlow<()>,
    ) -> Result<(), String> {
        if images.is_empty() { return self.generate(prompt, params, on_token); }
        let dspark = self.wants_dspark(params);
        let logits = self.prefill_with_images(prompt, images, params.max_tokens, dspark)?;
        if dspark {
            self.context = prompt.to_vec();
            let mut drafter = crate::speculative::Bridge { max: self.draft_max, always: false };
            let result = self.generate_speculative(prompt, params, on_token, logits, &mut drafter);
            self.context.clear();
            return result;
        }
        self.sample_logits(logits, prompt, params, on_token, false)
    }

    fn context_capacity(&self) -> Option<usize> {
        Some(self.context_capacity)
    }

    fn cached_tokens(&self) -> usize {
        self.reused
    }

    fn vision(&self) -> Option<VisionConfig> {
        self.vision.clone()
    }
}

#[cfg(all(test, unix))]
mod generation_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// Progress lines restart the reply timeout; silence past it still fails.
    #[test]
    fn progress_lines_extend_the_reply_timeout() {
        let dir = std::env::temp_dir().join(format!("phlegm-progress-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bridge = dir.join("fake-bridge");
        fs::write(
            &bridge,
            r#"#!/usr/bin/env python3
import json, sys, time
print(json.dumps({'ok': True, 'protocol': 1, 'engine': 'openflowlm-cpp-reference'}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r['command'] == 'busy':
        for i in range(4):
            time.sleep(0.4)
            print(json.dumps({'progress': True, 'position': i}), flush=True)
    else:
        time.sleep(1.5)
    print(json.dumps({'ok': True, 'command': r['command']}), flush=True)
"#,
        )
        .unwrap();
        let mut mode = fs::metadata(&bridge).unwrap().permissions();
        mode.set_mode(0o700);
        fs::set_permissions(&bridge, mode).unwrap();
        let mut process = Process::spawn(&bridge, 1, Duration::from_secs(1)).unwrap();
        let reply = process.request(json!({"command":"busy"})).unwrap();
        assert_eq!(reply["command"], "busy");
        assert!(process.request(json!({"command":"silent"})).unwrap_err().contains("timed out"));
        drop(process);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resident_bridge_resets_and_stops_across_requests() {
        let dir = std::env::temp_dir().join(format!("phlegm-bridge-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bridge = dir.join("fake-bridge");
        fs::write(
            &bridge,
            r#"#!/usr/bin/env python3
import json, struct, sys
print(json.dumps({'ok': True, 'protocol': 1, 'engine': 'openflowlm-cpp-reference'}), flush=True)
phase = 0
logits = b''
for line in sys.stdin:
    r = json.loads(line)
    cmd = r['command']
    if cmd == 'init':
        out = {'context_capacity': r['max_ctx'], 'real_vocab': 5}
    elif cmd == 'reset':
        phase = 0
        out = {}
    elif cmd == 'prefill_logits':
        assert phase == 0 and r['prompt'] == [0, 1]
        phase = 1
        out, logits = {}, struct.pack('<5f', 0, 0, 10, 0, 0)
    elif cmd == 'decode_logits':
        assert phase == 1 and r['token'] == 2
        phase = 2
        out, logits = {}, struct.pack('<5f', 0, 0, 0, 0, 10)
    elif cmd == 'quit':
        print(json.dumps({'ok': True}), flush=True)
        break
    else:
        raise RuntimeError(cmd)
    out['ok'] = True
    if logits:
        out['logits_f32_le_bytes'] = len(logits)
    sys.stdout.write(json.dumps(out) + '\n'); sys.stdout.flush()
    sys.stdout.buffer.write(logits); sys.stdout.buffer.flush()
    logits = b''
"#,
        )
        .unwrap();
        let mut mode = fs::metadata(&bridge).unwrap().permissions();
        mode.set_mode(0o700);
        fs::set_permissions(&bridge, mode).unwrap();
        let adapter_sha = format!("{:x}", Sha256::digest(BRIDGE_SOURCE));
        let files = BTreeMap::from([("bridge/bridge.cpp".into(), adapter_sha.clone())]);
        let sidecar = json!({"protocol":1, "engine":BACKEND_NAME, "source_commit":"0".repeat(40),
            "source_dirty":false, "source_tree_sha256":manifest_hash(&files), "engine_tree_sha256":ENGINE_TREE_SHA256,
            "adapter_sha256":adapter_sha, "binary_sha256":hash_file(&bridge).unwrap(),
            "compiler_flags":"fake test bridge", "source_files":files});
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        let opts = NpuOptions {
            bridge,
            model_dir: dir.clone(),
            kernel_dir: dir.clone(),
            turbo: false,
            context_capacity: 8,
            prefill_route: "auto".into(),
            prefill_mode: "fast".into(),
            threads: 1,
            request_timeout: Duration::from_secs(5),
            dispatch_timeout_ms: 1000,
            speculative: Default::default(),
        };
        let mut backend = NpuBackend::load(opts).unwrap();
        for _ in 0..2 {
            let mut params = GenParams {
                speculative: Default::default(),
                max_tokens: 4,
                sampler: crate::sampler::Sampler::new(0.0, 0, 1.0, 1.0, None),
                stop_ids: [4u32].into_iter().collect(),
                reuse_mark: None, images: Vec::new(),
            };
            let mut output = Vec::new();
            backend
                .generate(&[0, 1], &mut params, &mut |event| { output.push(event.id); std::ops::ControlFlow::Continue(()) })
                .unwrap();
            assert_eq!(output, vec![2]);
        }
        drop(backend);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A fake bridge with a recurrent layer: it tracks its position and mark the way bridge.cpp
    /// does and logs every command, so the test sees what phlegm asks of it across turns.
    #[test]
    fn resident_bridge_reuses_the_shared_prompt() {
        let dir = std::env::temp_dir().join(format!("phlegm-reuse-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bridge = dir.join("fake-bridge");
        let log = dir.join("log.jsonl");
        fs::write(
            &bridge,
            format!(
                r#"#!/usr/bin/env python3
import json, struct, sys
print(json.dumps({{'ok': True, 'protocol': 1, 'engine': 'openflowlm-cpp-reference'}}), flush=True)
log = open({log:?}, 'a')
pos, mark, T = 0, None, 4
LOGITS = struct.pack('<6f', 0, 0, 0, 0, 0, 10)
for line in sys.stdin:
    logits = b''
    r = json.loads(line)
    cmd = r['command']
    log.write(json.dumps({{k: v for k, v in r.items() if k != 'model_dir' and k != 'kernel_dir'}}) + '\n'); log.flush()
    if cmd == 'init':
        out = {{'context_capacity': r['max_ctx'], 'real_vocab': 6, 'recurrent_layers': 1}}
    elif cmd == 'reset':
        pos, mark, out = 0, None, {{}}
    elif cmd == 'rewind':
        assert r['pos'] == mark, (r, mark)
        pos, out = mark, {{'position': mark}}
    elif cmd == 'prefill_logits':
        at = r['mark'] - pos
        at -= at % T
        mark = pos + at
        pos += len(r['prompt'])
        out, logits = {{'mark': mark}}, LOGITS
    elif cmd == 'decode_logits':
        pos += 1
        out, logits = {{}}, LOGITS
    else:
        raise RuntimeError(cmd)
    out['ok'] = True
    if logits:
        out['logits_f32_le_bytes'] = len(logits)
    sys.stdout.write(json.dumps(out) + '\n'); sys.stdout.flush()
    sys.stdout.buffer.write(logits); sys.stdout.buffer.flush()
"#
            ),
        )
        .unwrap();
        let mut mode = fs::metadata(&bridge).unwrap().permissions();
        mode.set_mode(0o700);
        fs::set_permissions(&bridge, mode).unwrap();
        let adapter_sha = format!("{:x}", Sha256::digest(BRIDGE_SOURCE));
        let files = BTreeMap::from([("bridge/bridge.cpp".into(), adapter_sha.clone())]);
        let sidecar = json!({"protocol":1, "engine":BACKEND_NAME, "source_commit":"0".repeat(40),
            "source_dirty":false, "source_tree_sha256":manifest_hash(&files), "engine_tree_sha256":ENGINE_TREE_SHA256,
            "adapter_sha256":adapter_sha, "binary_sha256":hash_file(&bridge).unwrap(),
            "compiler_flags":"fake test bridge", "source_files":files});
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        let opts = NpuOptions {
            bridge,
            model_dir: dir.clone(),
            kernel_dir: dir.clone(),
            turbo: false,
            context_capacity: 64,
            prefill_route: "auto".into(),
            prefill_mode: "fast".into(),
            threads: 1,
            request_timeout: Duration::from_secs(5),
            dispatch_timeout_ms: 1000,
            speculative: Default::default(),
        };
        let mut backend = NpuBackend::load(opts).unwrap();
        let mut turn = |prompt: &[u32], mark: usize| {
            let mut params = GenParams {
                speculative: Default::default(),
                max_tokens: 3,
                sampler: crate::sampler::Sampler::new(0.0, 0, 1.0, 1.0, None),
                stop_ids: std::collections::HashSet::new(),
                reuse_mark: Some(mark), images: Vec::new(),
            };
            let mut output = Vec::new();
            backend.generate(prompt, &mut params, &mut |event| { output.push(event.id); std::ops::ControlFlow::Continue(()) }).unwrap();
            assert_eq!(output, vec![5, 5, 5]);
            backend.cached_tokens()
        };
        // Turn 1: 10 messages tokens + a 2-token generation prompt; mark asked at 10, lands on 8.
        let first: Vec<u32> = [vec![1; 10], vec![2, 3]].concat();
        assert_eq!(turn(&first, 10), 0);
        // Turn 2 re-renders turn 1's reply differently after token 11: back to the mark at 8.
        let second: Vec<u32> = [vec![1; 10], vec![2, 4, 4], vec![1; 7], vec![2, 3]].concat();
        assert_eq!(turn(&second, 20), 8);
        // Turn 3 extends everything the bridge holds (turn 2's prompt and its two fed tokens).
        let third: Vec<u32> = [second.clone(), vec![5, 5, 1, 2, 3]].concat();
        assert_eq!(turn(&third, third.len() - 2), second.len() + 2);
        // A different conversation starts over.
        assert_eq!(turn(&[3, 3, 3], 2), 0);
        let commands: Vec<Value> = fs::read_to_string(&log)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|v| v["command"] != "decode_logits" && v["command"] != "init")
            .map(|mut v| {
                if let Some(p) = v.get("prompt") {
                    v["prompt"] = json!(p.as_array().unwrap().len());
                }
                v
            })
            .collect();
        assert_eq!(
            commands,
            vec![
                json!({"command":"reset"}),
                json!({"command":"prefill_logits", "prompt":12, "mark":10}),
                json!({"command":"rewind", "pos":8}),
                json!({"command":"prefill_logits", "prompt":14, "mark":20}),
                json!({"command":"prefill_logits", "prompt":3, "mark":third.len() - 2}),
                json!({"command":"reset"}),
                json!({"command":"prefill_logits", "prompt":3, "mark":2}),
            ]
        );
        // Stop after the second callback: only the first token was run. The
        // callback's final verified token must not be added to the kept context.
        let before = fs::read_to_string(&log).unwrap().lines().count();
        let early = vec![3, 3, 3, 5, 5, 1, 2];
        let mut params = GenParams {
            speculative: Default::default(),
            max_tokens: 8,
            sampler: crate::sampler::Sampler::new(0.0, 0, 1.0, 1.0, None),
            stop_ids: Default::default(), reuse_mark: Some(6), images: Vec::new(),
        };
        let mut seen = 0;
        backend.generate(&early, &mut params, &mut |event| {
            assert_eq!(event.id, 5);
            assert_eq!(event.logits.unwrap(), &[0., 0., 0., 0., 0., 10.]);
            seen += 1;
            if seen == 2 { std::ops::ControlFlow::Break(()) } else { std::ops::ControlFlow::Continue(()) }
        }).unwrap();
        assert_eq!(seen, 2);
        assert_eq!(backend.context, [early.clone(), vec![5]].concat());
        assert_eq!(backend.mark, Some(5)); // mark rounded by the bridge relative to reuse start
        let follow = [early.clone(), vec![5, 5, 1]].concat();
        params.max_tokens = 1;
        params.reuse_mark = Some(follow.len());
        backend.generate(&follow, &mut params, &mut |_| std::ops::ControlFlow::Break(())).unwrap();
        assert_eq!(backend.cached_tokens(), early.len() + 1);
        assert_eq!(backend.context, follow);
        let added: Vec<Value> = fs::read_to_string(&log).unwrap().lines().skip(before)
            .map(|s| serde_json::from_str(s).unwrap()).collect();
        assert_eq!(added, vec![
            json!({"command":"prefill_logits", "prompt":[1,2], "mark":6}),
            json!({"command":"decode_logits", "token":5}),
            json!({"command":"prefill_logits", "prompt":[5,1], "mark":10}),
        ]);
        drop(backend);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reuse_start_takes_the_longest_valid_start() {
        let ctx = [1, 2, 3, 4, 5, 6];
        // without reuse, always a reset
        assert_eq!(reuse_start(&ctx, &[], Some(4), None, &[1, 2, 3, 4, 5, 6, 7], &[]), (0, Start::Reset));
        // extends the context: append, even past the mark
        assert_eq!(reuse_start(&ctx, &[], Some(4), Some(true), &[1, 2, 3, 4, 5, 6, 7], &[]), (6, Start::Append));
        // parts after the mark: back to it; before it: nothing to reuse on a recurrent model
        assert_eq!(reuse_start(&ctx, &[], Some(4), Some(true), &[1, 2, 3, 4, 5, 9], &[]), (4, Start::Rewind(4)));
        assert_eq!(reuse_start(&ctx, &[], Some(4), Some(true), &[1, 2, 3, 9], &[]), (0, Start::Reset));
        // attention only: back to wherever the prompts part
        assert_eq!(reuse_start(&ctx, &[], None, Some(false), &[1, 2, 3, 9], &[]), (3, Start::Rewind(3)));
        // the same prompt again keeps one token to prefill
        assert_eq!(reuse_start(&ctx, &[], None, Some(false), &ctx, &[]), (5, Start::Rewind(5)));
        assert_eq!(reuse_start(&ctx, &[], Some(6), Some(true), &ctx, &[]), (0, Start::Reset));
        assert_eq!(reuse_start(&ctx, &[], Some(4), Some(true), &ctx, &[]), (4, Start::Rewind(4)));
    }

    #[test]
    fn reuse_start_keeps_images_apart() {
        let run = |start, sha: u8| ImageRun { start, len: 4, size: (64, 64), sha256: [sha; 32], image: 0 };
        // 1 2 [9 9 9 9] 3 4 5: an image at 2..6.
        let ctx = [1, 2, 9, 9, 9, 9, 3, 4, 5];
        let same = [run(2, 7)];
        let longer = [&ctx[..], &[6, 7]].concat();
        // The same image: reuse as before.
        assert_eq!(reuse_start(&ctx, &same, None, Some(true), &longer, &same), (9, Start::Append));
        assert_eq!(reuse_start(&ctx, &same, None, Some(false), &[1, 2, 9, 9, 9, 9, 3, 8], &same), (7, Start::Rewind(7)));
        // Other pixels, same ids: the shared prefix ends where the image starts.
        let other = [run(2, 8)];
        assert_eq!(reuse_start(&ctx, &same, None, Some(true), &longer, &other), (0, Start::Reset));
        assert_eq!(reuse_start(&ctx, &same, None, Some(false), &longer, &other), (2, Start::Rewind(2)));
        assert_eq!(reuse_start(&ctx, &same, Some(2), Some(true), &longer, &other), (2, Start::Rewind(2)));
        // Absent on one side (a user who typed the image token ids): the same.
        assert_eq!(reuse_start(&ctx, &[], None, Some(false), &longer, &same), (2, Start::Rewind(2)));
        assert_eq!(reuse_start(&ctx, &same, None, Some(false), &longer, &[]), (2, Start::Rewind(2)));
        // Prompts parting inside a run: back to its start.
        assert_eq!(reuse_start(&ctx, &same, None, Some(false), &[1, 2, 9, 9, 8, 8], &[]), (2, Start::Rewind(2)));
        // A mark inside a run is never used.
        assert_eq!(reuse_start(&ctx, &same, Some(4), Some(true), &[1, 2, 9, 9, 9, 9, 3, 8], &same), (0, Start::Reset));
        assert_eq!(reuse_start(&ctx, &same, Some(6), Some(true), &[1, 2, 9, 9, 9, 9, 3, 8], &same), (6, Start::Rewind(6)));
        // An image at the very end of the prompt still keeps one token to prefill, outside it.
        let tail = [run(5, 7)];
        let ends = [1, 2, 3, 4, 5, 9, 9, 9, 9];
        assert_eq!(reuse_start(&ends, &tail, None, Some(false), &ends, &tail), (5, Start::Rewind(5)));
    }

    /// The bridge receives the images per the contract: `images` + `pixels_bytes` then the RGB8
    /// bytes, only for runs after the reuse start, and a mark moved out of an image run.
    #[test]
    fn resident_bridge_sends_images_after_the_request_line() {
        let dir = std::env::temp_dir().join(format!("phlegm-image-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bridge = dir.join("fake-bridge");
        let log = dir.join("log.jsonl");
        fs::write(
            &bridge,
            format!(
                r#"#!/usr/bin/env python3
import hashlib, json, struct, sys
print(json.dumps({{'ok': True, 'protocol': 1, 'engine': 'openflowlm-cpp-reference'}}), flush=True)
log = open({log:?}, 'a')
pos, mark = 0, None
LOGITS = struct.pack('<6f', 0, 0, 0, 0, 0, 10)
VISION = {{'image_token_id': 4, 'patch': 16, 'merge': 2, 'min_pixels': 1024, 'max_pixels': 1003520,
          'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5], 'placeholder': '<|vision_start|><|image_pad|><|vision_end|>',
          'video': {{'token_id': 0, 'temporal': 2, 'placeholder': '<|vision_start|><|video_pad|><|vision_end|>'}}}}
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    logits = b''
    r = json.loads(line)
    cmd = r['command']
    if 'pixels_bytes' in r:
        px = sys.stdin.buffer.read(r['pixels_bytes'])
        assert len(px) == r['pixels_bytes'] == sum(i['width'] * i['height'] * 3 * i.get('frames', 1) for i in r['images'])
        r['pixels_sha256'] = hashlib.sha256(px).hexdigest()
    log.write(json.dumps({{k: v for k, v in r.items() if k != 'model_dir' and k != 'kernel_dir'}}) + '\n'); log.flush()
    if cmd == 'init':
        out = {{'context_capacity': r['max_ctx'], 'real_vocab': 6, 'recurrent_layers': 1, 'vision': VISION}}
    elif cmd == 'reset':
        pos, mark, out = 0, None, {{}}
    elif cmd == 'rewind':
        assert r['pos'] == mark, (r, mark)
        pos, out = mark, {{'position': mark}}
    elif cmd == 'prefill_logits':
        mark = r['mark']
        pos += len(r['prompt'])
        out, logits = {{'mark': mark}}, LOGITS
    elif cmd == 'decode_logits':
        pos += 1
        out, logits = {{}}, LOGITS
    else:
        raise RuntimeError(cmd)
    out['ok'] = True
    if logits:
        out['logits_f32_le_bytes'] = len(logits)
    sys.stdout.write(json.dumps(out) + '\n'); sys.stdout.flush()
    sys.stdout.buffer.write(logits); sys.stdout.buffer.flush()
"#
            ),
        )
        .unwrap();
        let mut mode = fs::metadata(&bridge).unwrap().permissions();
        mode.set_mode(0o700);
        fs::set_permissions(&bridge, mode).unwrap();
        let adapter_sha = format!("{:x}", Sha256::digest(BRIDGE_SOURCE));
        let files = BTreeMap::from([("bridge/bridge.cpp".into(), adapter_sha.clone())]);
        let sidecar = json!({"protocol":1, "engine":BACKEND_NAME, "source_commit":"0".repeat(40),
            "source_dirty":false, "source_tree_sha256":manifest_hash(&files), "engine_tree_sha256":ENGINE_TREE_SHA256,
            "adapter_sha256":adapter_sha, "binary_sha256":hash_file(&bridge).unwrap(),
            "compiler_flags":"fake test bridge", "source_files":files});
        fs::write(bridge.with_extension("build.json"), sidecar.to_string()).unwrap();
        let opts = NpuOptions {
            bridge,
            model_dir: dir.clone(),
            kernel_dir: dir.clone(),
            turbo: false,
            context_capacity: 64,
            prefill_route: "auto".into(),
            prefill_mode: "fast".into(),
            threads: 1,
            request_timeout: Duration::from_secs(5),
            dispatch_timeout_ms: 1000,
            speculative: Default::default(),
        };
        let mut backend = NpuBackend::load(opts).unwrap();
        let vision = backend.vision().unwrap();
        assert_eq!((vision.image_token_id, vision.factor()), (4, 32));
        // A 64x32 image: (64/16)*(32/16)/4 = 2 tokens.
        let image = |v: u8| crate::vision::PromptImage::new(64, 32, vec![v; 64 * 32 * 3]);
        let mut turn = |prompt: &[u32], images: Vec<crate::vision::PromptImage>, mark: usize| {
            let mut params = GenParams {
                speculative: Default::default(),
                max_tokens: 1,
                sampler: crate::sampler::Sampler::new(0.0, 0, 1.0, 1.0, None),
                stop_ids: Default::default(),
                reuse_mark: Some(mark),
                images,
            };
            backend.generate(prompt, &mut params, &mut |_| std::ops::ControlFlow::Continue(())).unwrap();
            backend.cached_tokens()
        };
        let first = [1, 4, 4, 2, 3];
        assert_eq!(turn(&first, vec![image(1)], 2), 0); // mark 2 splits the run: sent as 1
        // The same image and a second one: back to the mark before the first, both sent.
        let second = [1, 4, 4, 2, 5, 4, 4, 3];
        assert_eq!(turn(&second, vec![image(1), image(2)], 5), 1);
        // Other pixels in the first image, same token ids: the mark at 5 is past it, so a reset.
        assert_eq!(turn(&second, vec![image(3), image(2)], 5), 0);
        // Extending that prompt: both runs are in the reused part and are not sent again.
        let third = [&second[..], &[2, 3]].concat();
        assert_eq!(turn(&third, vec![image(3), image(2)], 9), 8);
        let sha = |v: u8, n: usize| format!("{:x}", Sha256::digest(vec![v; 64 * 32 * 3 * n]));
        let both = format!("{:x}", Sha256::digest([vec![3u8; 64 * 32 * 3], vec![2u8; 64 * 32 * 3]].concat()));
        let video_prompt = [1, 0, 0, 3];
        let video = |first, last| {
            let mut group = crate::vision::PromptImage::new(64, 32, [vec![first; 6144], vec![last; 6144]].concat());
            group.frame_count = Some(2);
            group
        };
        assert_eq!(turn(&video_prompt, vec![video(1, 2)], 4), 0);
        // Reversed pixels under the same tokens must invalidate the previous visual prefix.
        assert_eq!(turn(&video_prompt, vec![video(2, 1)], 4), 0);
        let commands: Vec<Value> = fs::read_to_string(&log).unwrap().lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|v| v["command"] != "init")
            .collect();
        assert_eq!(commands, vec![
            json!({"command":"reset"}),
            json!({"command":"prefill_logits", "prompt":first, "mark":1, "images":[{"width":64,"height":32}],
                   "pixels_bytes":6144, "pixels_sha256":sha(1, 1)}),
            json!({"command":"rewind", "pos":1}),
            json!({"command":"prefill_logits", "prompt":[4, 4, 2, 5, 4, 4, 3], "mark":5,
                   "images":[{"width":64,"height":32}, {"width":64,"height":32}], "pixels_bytes":12288,
                   "pixels_sha256":format!("{:x}", Sha256::digest([vec![1u8; 6144], vec![2u8; 6144]].concat()))}),
            json!({"command":"reset"}),
            json!({"command":"prefill_logits", "prompt":second, "mark":5,
                   "images":[{"width":64,"height":32}, {"width":64,"height":32}], "pixels_bytes":12288, "pixels_sha256":both}),
            json!({"command":"prefill_logits", "prompt":[2, 3], "mark":9}),
            json!({"command":"reset"}),
            json!({"command":"prefill_logits", "prompt":video_prompt, "mark":4,
                   "images":[{"width":64,"height":32,"frames":2}], "pixels_bytes":12288,
                   "pixels_sha256":format!("{:x}", Sha256::digest([vec![1u8; 6144], vec![2u8; 6144]].concat()))}),
            json!({"command":"reset"}),
            json!({"command":"prefill_logits", "prompt":video_prompt, "mark":4,
                   "images":[{"width":64,"height":32,"frames":2}], "pixels_bytes":12288,
                   "pixels_sha256":format!("{:x}", Sha256::digest([vec![2u8; 6144], vec![1u8; 6144]].concat()))}),
        ]);
        drop(backend);
        fs::remove_dir_all(dir).unwrap();
    }
}
