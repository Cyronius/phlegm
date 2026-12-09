use phlegm_core::{
    asr::{self, Whisper},
    server::ServerConfig,
};
use serde_json::json;
use std::{collections::HashMap, path::PathBuf, time::Instant};

const COMMON: &[&str] = &["--asr-model", "--asr-worker", "--kernels", "--threads"];

fn check_flags(opts: &HashMap<String, String>, specific: &[&str]) -> Result<(), String> {
    if let Some(key) = opts
        .keys()
        .find(|key| !COMMON.contains(&key.as_str()) && !specific.contains(&key.as_str()))
    {
        return Err(format!("unknown transcription option {key}"));
    }
    Ok(())
}

fn load(opts: &HashMap<String, String>) -> Result<Whisper, String> {
    let model = PathBuf::from(super::required(opts, "--asr-model")?);
    let kernels = opts
        .get("--kernels")
        .map(PathBuf::from)
        .unwrap_or_else(|| model.join("open_kernels"));
    let worker = match opts.get("--asr-worker") {
        Some(path) => PathBuf::from(path),
        None => std::env::current_exe()
            .map_err(|err| err.to_string())?
            .with_file_name(format!(
                "phlegm-whisper-worker{}",
                std::env::consts::EXE_SUFFIX
            )),
    };
    let threads = opts
        .get("--threads")
        .map(|raw| {
            raw.parse::<usize>()
                .ok()
                .filter(|&n| (1..=1024).contains(&n))
                .ok_or("invalid --threads")
        })
        .transpose()?
        .unwrap_or_else(super::default_threads);
    Whisper::load(worker, model, kernels, threads)
}

fn audio(opts: &HashMap<String, String>) -> Result<Vec<u8>, String> {
    let file = super::required(opts, "--audio")?;
    let input = std::fs::read(&file).map_err(|err| format!("reading {file}: {err}"))?;
    asr::decode_audio(input)
}

pub fn run(opts: &HashMap<String, String>) -> Result<(), String> {
    check_flags(
        opts,
        &["--audio", "--language", "--prompt", "--temperature"],
    )?;
    let temperature = opts
        .get("--temperature")
        .map(|raw| asr::parse_temperature(raw))
        .transpose()?;
    let pcm = audio(opts)?;
    let mut worker = load(opts)?;
    let prompt = worker.prompt_tokens(opts.get("--prompt").map_or("", String::as_str))?;
    let result = worker.transcribe_at_temperature(
        &pcm,
        opts.get("--language").map_or("auto", String::as_str),
        &prompt,
        temperature,
    )?;
    println!("{}", worker.text(&result.tokens)?);
    Ok(())
}

pub fn serve(opts: &HashMap<String, String>, mut cfg: ServerConfig) -> Result<(), String> {
    check_flags(
        opts,
        &[
            "--asr-model-name",
            "--host",
            "--port",
            "--api-key",
            "--allowed-origins",
        ],
    )?;
    cfg.model_id = opts
        .get("--asr-model-name")
        .cloned()
        .unwrap_or_else(|| "whisper-v3-turbo".into());
    if cfg.model_id.trim().is_empty() {
        return Err("--asr-model-name must not be empty".into());
    }
    asr::serve(load(opts)?, cfg)
}

pub fn bench(opts: &HashMap<String, String>) -> Result<(), String> {
    check_flags(opts, &["--audio", "--language", "--prompt", "--runs"])?;
    let runs = opts
        .get("--runs")
        .map(|raw| {
            raw.parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or("invalid --runs")
        })
        .transpose()?
        .unwrap_or(3);
    let language = opts.get("--language").map_or("auto", String::as_str);
    let start = Instant::now();
    let pcm = audio(opts)?;
    let media_decode_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut worker = load(opts)?;
    let startup_s = start.elapsed().as_secs_f64();
    let prompt = worker.prompt_tokens(opts.get("--prompt").map_or("", String::as_str))?;
    let warmup = worker.transcribe(&pcm, language, &prompt)?;
    let mut samples = Vec::with_capacity(runs);
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        let result = worker.transcribe(&pcm, language, &prompt)?;
        let inference_s = start.elapsed().as_secs_f64();
        if result.tokens != warmup.tokens {
            return Err("Whisper greedy token IDs changed across benchmark trials".into());
        }
        times.push(inference_s);
        samples.push(json!({"inference_s": inference_s, "profile": result.profile}));
    }
    times.sort_by(f64::total_cmp);
    let median = (times[(runs - 1) / 2] + times[runs / 2]) / 2.0;
    let duration = pcm.len() as f64 / 32_000.0;
    let output = json!({
        "audio_s": duration, "media_decode_s": media_decode_s, "worker_startup_s": startup_s,
        "warmup_runs": 1, "samples": samples, "median_inference_s": median,
        "median_real_time_factor": median / duration, "transcript_tokens": warmup.tokens.len(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&output).map_err(|err| err.to_string())?
    );
    Ok(())
}
