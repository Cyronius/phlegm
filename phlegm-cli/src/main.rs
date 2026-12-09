use phlegm_core::backend::{Backend, GenParams};
use phlegm_core::bench::reference::{NpuBackend, NpuOptions};
use phlegm_core::image::{self, ImageConfig, ImageRequest};
use phlegm_core::mock_backend::MockBackend;
use phlegm_core::reasoning_effort::template_kwargs;
use phlegm_core::sampler::Sampler;
use phlegm_core::server::{self, penalties_for, penalties_from_settings, GenDefaults, ServerConfig};
use phlegm_core::settings::{Config, Resolved};
use phlegm_core::tokenizer::{ChatMessage, Tokenizer};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

mod bench;
mod asr;
mod embedding_pack;
mod multi_model;

const USAGE: &str = "usage: phlegm <command>

commands:
  run --model-dir DIR [--kernels DIR] [--bridge EXE] --prompt TEXT [--image FILE ...] [--max-tokens N (0 or -1: until the context is full)] [--seed N] [--turbo]
  run --asr-model DIR --audio FILE [--kernels DIR] [--asr-worker EXE] [--language CODE] [--prompt TEXT]
  serve [--models-dir DIR] [--image-config JSON[,JSON...]] [--keep-alive SECONDS|-1] [--queue-timeout SECONDS]
  serve --model-dir DIR [--kernels DIR] [--bridge EXE] [--turbo] [--host 127.0.0.1] [--port 52625]
  serve --embed-model DIR [--embed-python PYTHON] [--embed-source DIR] [--embed-model-name NAME]
  serve --embed-model PACK --embed-worker EXE --embed-design DIR [--embed-attention DIR] [--embed-model-name NAME]
    [--embed-short-design DIR [--embed-short-attention DIR]]
    [--embed-mid-design DIR[;DIR...] [--embed-mid-attention DIR[;DIR...]]]
    GGUF input uses --embed-packer EXE --embed-gguf-sha256 HASH
    [--embed-pack-cache DIR] [--embed-pack-script FILE] [--embed-python PYTHON]
  serve --asr-model DIR [--asr-model-name NAME] [--kernels DIR] [--asr-worker EXE]
  serve --mock [--host H] [--port N]
  every serve: [--api-key KEY] [--allowed-origins ORIGINS]   (--host / --port override PHLEGM_HOST / PHLEGM_PORT)
  config show [--model-dir DIR | --config-model TAG] [--json]   the settings in effect, and where each comes from
  config set [--model-dir DIR | --config-model TAG] --config-key KEY --config-value VALUE
  config unset [--model-dir DIR | --config-model TAG] --config-key KEY
  config list                                                   the registry's models
  image --config JSON --prompt TEXT --out DIR [--image REF] [--size 512x512] [--steps N] [--guidance N]
        [--projected-conditioning FILE]   experimental FLUX.2 klein conditioning input
  serve-images --config JSON [--host 127.0.0.1] [--port 52626]
  bench     benchmark protocol, machine metadata, and result validation
  bench transcribe --asr-model DIR --audio FILE [--runs N] [--kernels DIR] [--asr-worker EXE] [--prompt TEXT]
  version   print the version

run and serve take the model's settings (phlegm config show --model-dir DIR), each overridable by its flag:
  --max-ctx N  --prefill-route auto|block|sequential  --prefill-mode fast|lean  --think true|false
  --speculative off|auto|lookup|mtp|dflash2
  --reasoning-effort default|none|minimal|low|medium|high|xhigh
  --temperature T  --top-k K  --top-p P  --repetition-penalty R  --max-tokens N
  --presence-penalty P  --frequency-penalty F  --repetition-penalty-scope context|response
  --length-bias B --length-bias-start N --length-bias-window N  --think-end-bias B --think-end-start N --think-end-window N
--turbo selects experimental lower-precision kernels from DIR/turbo; requires a matching bundle.
--kernels defaults to DIR/open_kernels; --bridge selects a reference bridge explicitly.";

fn flags(args: &[String]) -> Result<HashMap<String, String>, String> {
    let mut out = HashMap::new();
    let mut at = 0;
    while at < args.len() {
        let key = &args[at];
        if key == "--mock" || key == "--turbo" || key == "--json" {
            if out.insert(key.clone(), "true".into()).is_some() {
                return Err(format!("duplicate option {key}"));
            }
            at += 1;
            continue;
        }
        if !key.starts_with("--") || at + 1 >= args.len() || args[at + 1].starts_with("--") {
            return Err(format!("expected a value after {key}"));
        }
        if out.insert(key.clone(), args[at + 1].clone()).is_some() {
            return Err(format!("duplicate option {key}"));
        }
        at += 2;
    }
    Ok(out)
}

fn required(map: &HashMap<String, String>, key: &str) -> Result<String, String> {
    map.get(key)
        .cloned()
        .ok_or_else(|| format!("missing {key}"))
}

/// The model's settings (SERVER-SETTINGS): the registry and the user's settings.json under the
/// command line. `run` and `serve` take every sampling, template and prefill default from here.
fn model_settings(map: &HashMap<String, String>) -> Result<Resolved, String> {
    let cfg = Config::load()?;
    for w in &cfg.warnings {
        eprintln!("phlegm: {w}");
    }
    let dir = map.get("--model-dir").map(PathBuf::from);
    let tag = cfg.model_ref(map.get("--config-model").map(String::as_str), dir.as_deref())?;
    cfg.resolve(tag.as_deref(), dir.as_deref(), map)
}

/// The bridge's host threads (OpenMP) when `--threads` is not given: half the logical CPUs, 4 to 16.
/// The block routes' host stages (attention, transposes, norms) scale with them; decode does not
/// care. 2026-11-04, LFM3, 8192-token prompt: 55.6 / 57.0 s at 4 threads, 36.3 / 33.4 s at 16,
/// bit-identical logits (`target/npu-dev/prefill-prof/thr-lfm3.json`).
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(4, 16))
}

fn npu_options(map: &HashMap<String, String>, settings: &Resolved) -> Result<NpuOptions, String> {
    let number = |key: &str, default: usize| -> Result<usize, String> {
        map.get(key)
            .map(|v| v.parse().map_err(|_| format!("invalid {key}")))
            .unwrap_or(Ok(default))
    };
    let model_dir = PathBuf::from(required(map, "--model-dir")?);
    let kernel_dir = map.get("--kernels").map(PathBuf::from).unwrap_or_else(|| model_dir.join("open_kernels"));
    let bridge = phlegm_core::bridge_resolver::resolve_bridge(map.get("--bridge").map(std::path::Path::new), &kernel_dir)?;
    Ok(NpuOptions {
        model_dir,
        kernel_dir,
        turbo: map.contains_key("--turbo"),
        bridge,
        context_capacity: settings.usize("ctx_len"),
        threads: number("--threads", default_threads())?,
        prefill_route: settings.str("prefill_route"),
        prefill_mode: settings.str("prefill_mode"),
        request_timeout: Duration::from_secs(number("--timeout", 600)? as u64),
        dispatch_timeout_ms: u32::try_from(number("--dispatch-timeout-ms", 120_000)?)
            .map_err(|_| "invalid --dispatch-timeout-ms".to_string())?,
        speculative: settings.speculative()?,
    })
}

// Like llama.cpp (`-n -1`, its default): generate until a stop token or the end of the context.
// A positive --max-tokens bounds the reply, clamped to the room the context has left.
/// Split off every `--image VALUE` pair (repeatable), leaving the other arguments.
fn take_images(args: &[String]) -> Result<(Vec<String>, Vec<String>), String> {
    let (mut rest, mut images) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < args.len() {
        if args[at] == "--image" {
            let value = args.get(at + 1).filter(|v| !v.starts_with("--")).ok_or("expected a value after --image")?;
            images.push(value.clone());
            at += 2;
        } else {
            rest.push(args[at].clone());
            at += 1;
        }
    }
    Ok((rest, images))
}

/// `--image` files as the user message's image parts (SERVER-IMAGE-INPUT), before the text.
fn image_parts(paths: &[String], prompt: &str) -> Result<serde_json::Value, String> {
    let mut parts = Vec::new();
    for p in paths {
        let path = std::fs::canonicalize(p).map_err(|e| format!("--image {p}: {e}"))?;
        let path = path.to_str().ok_or_else(|| format!("--image {p}: path is not UTF-8"))?;
        let url = format!("file://{}", path.replace('%', "%25"));
        parts.push(serde_json::json!({"type": "image_url", "image_url": {"url": url}}));
    }
    parts.push(serde_json::json!({"type": "text", "text": prompt}));
    Ok(serde_json::Value::Array(parts))
}

fn run(args: &[String]) -> Result<(), String> {
    let (args, image_paths) = take_images(args)?;
    let mut opts = flags(&args)?;
    if opts.contains_key("--asr-model") {
        if !image_paths.is_empty() { return Err("--image is not a transcription option".into()); }
        return asr::run(&opts);
    }
    // -1 (llama.cpp's spelling) and 0 both mean until a stop token or the end of the context.
    if opts.get("--max-tokens").is_some_and(|v| v == "-1") {
        opts.insert("--max-tokens".into(), "0".into());
    }
    let settings = model_settings(&opts)?;
    let npu = npu_options(&opts, &settings)?;
    let prompt = required(&opts, "--prompt")?;
    let requested = settings.usize("max_tokens");
    let seed = opts
        .get("--seed")
        .map(|v| v.parse::<u64>().map_err(|_| "invalid --seed".to_string()))
        .transpose()?;
    let tokenizer = Tokenizer::load(&npu.model_dir)?;
    let defaults = GenDefaults::from_settings(&settings)?;
    let kwargs = template_kwargs(&defaults.thinking, tokenizer.template_vars(), defaults.effort_levels.as_ref());
    // With images the bridge's vision description (its `init` reply) is needed first.
    let capacity = npu.context_capacity;
    let mut npu = Some(npu);
    let mut loaded = None;
    let mut images = Vec::new();
    let content = if image_paths.is_empty() {
        prompt
    } else {
        let backend = NpuBackend::load(npu.take().unwrap())?;
        let vision = backend.vision();
        loaded = Some(backend);
        phlegm_core::vision::message_content(Some(&image_parts(&image_paths, &prompt)?), vision.as_ref(), true, &mut images)?
    };
    let text = tokenizer.render_chat(
        &[ChatMessage {
            role: "user".into(),
            content,
            ..Default::default()
        }],
        true,
        &kwargs,
    )?;
    let mut ids = tokenizer.encode(&text)?;
    if let Some(vision) = loaded.as_ref().and_then(|b| b.vision()) {
        ids = phlegm_core::vision::expand(&ids, &images, &vision)?.ids;
    }
    // The backend holds prompt + max_tokens - 1 tokens (the last one is never fed back).
    if ids.len() > capacity {
        return Err(format!(
            "prompt is {} tokens; --max-ctx {capacity} holds fewer",
            ids.len()
        ));
    }
    let room = capacity + 1 - ids.len();
    let max_tokens = if requested == 0 { room } else { requested.min(room) };
    let mut backend = match loaded {
        Some(b) => b,
        None => NpuBackend::load(npu.take().unwrap())?,
    };
    let mut output = Vec::new();
    let mut params = GenParams {
        speculative: settings.speculative()?,
        max_tokens,
        sampler: Sampler::new(
            settings.f32("temperature"),
            settings.usize("top_k"),
            settings.f32("top_p"),
            settings.f32("repetition_penalty"),
            seed,
        )
        .with_penalties(penalties_for(
            penalties_from_settings(&settings),
            &tokenizer.stop_ids(),
            tokenizer.think_end_id(),
        )),
        stop_ids: tokenizer.stop_ids(),
        reuse_mark: None,
        images,
    };
    backend.generate(&ids, &mut params, &mut |event| { output.push(event.id); std::ops::ControlFlow::Continue(()) })?;
    let reply = tokenizer.decode(&output)?;
    // A reasoning model (harmony, Gemma 4's thought channel, Qwen's <think>) thinks before it
    // answers: the reasoning on stderr, the answer alone on stdout.
    match tokenizer.reasoning_for(&text) {
        Some(r) => {
            let (reasoning, answer) = r.split(&reply);
            if !reasoning.is_empty() {
                eprintln!("[reasoning]\n{reasoning}\n[/reasoning]");
            }
            if answer.is_empty() && output.len() >= max_tokens {
                if max_tokens == room {
                    eprintln!("[no answer before the context filled; raise --max-ctx]");
                } else {
                    eprintln!("[no answer within --max-tokens {max_tokens}; raise it]");
                }
            }
            println!("{answer}");
        }
        None => println!("{reply}"),
    }
    Ok(())
}

fn serve(args: &[String]) -> Result<(), String> {
    let opts = flags(args)?;
    let mut cfg = ServerConfig::from_env();
    if let Some(key) = opts.get("--api-key") {
        if key.is_empty() { return Err("--api-key must not be empty".into()); }
        cfg.api_key = Some(key.clone());
    }
    if let Some(origins) = opts.get("--allowed-origins") {
        cfg.allowed_origins = origins.clone();
    }
    if let Some(host) = opts.get("--host") {
        cfg.host = host.clone();
    }
    if let Some(port) = opts.get("--port") {
        cfg.port = port.parse().map_err(|_| "invalid --port".to_string())?;
    }
    if opts.contains_key("--asr-model") {
        return asr::serve(&opts, cfg);
    }
    if let Some(dir) = opts.get("--embed-model") {
        if ["--mock", "--model-dir", "--kernels", "--bridge", "--turbo", "--models-dir", "--image-config", "--keep-alive", "--queue-timeout"].iter().any(|k| opts.contains_key(*k)) {
            return Err("--embed-model serves an embedding model alone; do not combine with chat backend options".into());
        }
        let model_dir = PathBuf::from(dir);
        let worker = opts.get("--embed-worker");
        let default_name = if worker.is_some() { model_dir.file_stem() } else { model_dir.file_name() };
        let model_id = opts.get("--embed-model-name").cloned()
            .or_else(|| default_name.and_then(|v| v.to_str()).map(str::to_owned))
            .ok_or("invalid embedding model name")?;
        if model_id.is_empty() { return Err("embedding model name must not be empty".into()); }
        if let Some(worker) = worker {
            if opts.contains_key("--embed-source") {
                return Err("--embed-worker cannot be combined with Trit embedding options".into());
            }
            let design = opts.get("--embed-design").ok_or("--embed-worker requires --embed-design")?;
            let routes = embedding_pack::routes(|name| opts.get(name).map(String::as_str))?;
            let design = std::path::Path::new(design);
            let pack = embedding_pack::prepare(&model_dir, design, |name| opts.get(name).map(String::as_str))?;
            let designs: Vec<_> = routes.iter().map(|(d, _)| d.as_path()).collect();
            let packs = embedding_pack::route_packs(&model_dir, design, &designs, |name| opts.get(name).map(String::as_str))?;
            let routes: Vec<_> = routes.iter().zip(&packs)
                .map(|((d, a), p)| (d.as_path(), a.as_deref(), p.as_deref())).collect();
            let embedder = phlegm_core::embeddings::ResidentEmbeddingBackend::load_npue_routed(
                model_id,
                std::path::Path::new(worker),
                &pack.path,
                design,
                opts.get("--embed-attention").map(std::path::Path::new),
                &routes,
            )?;
            return server::serve_embeddings(Box::new(embedder), cfg);
        }
        if embedding_pack::is_gguf(&model_dir)
            || ["--embed-design", "--embed-attention", "--embed-short-design", "--embed-short-attention", "--embed-mid-design", "--embed-mid-attention"]
                .iter().chain(embedding_pack::FLAGS).any(|name| opts.contains_key(*name))
        {
            return Err("GGUF models and NPUE options require --embed-worker".into());
        }
        let python = opts.get("--embed-python").cloned().or_else(|| std::env::var("PHLEGM_EMBED_PYTHON").ok()).unwrap_or_else(|| "python3".into());
        let source = opts.get("--embed-source").map(PathBuf::from).or_else(|| std::env::var_os("PHLEGM_EMBED_SOURCE").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../open-kernels/open_kernels/designs/trit_embed"));
        let embedder = phlegm_core::embeddings::TritEmbeddingBackend::load(model_id, std::path::Path::new(&python), &source, &model_dir)?;
        return server::serve_embeddings(Box::new(embedder), cfg);
    }
    if ["--embed-worker", "--embed-design", "--embed-attention", "--embed-short-design", "--embed-short-attention", "--embed-mid-design", "--embed-mid-attention"]
        .iter().chain(embedding_pack::FLAGS).any(|name| opts.contains_key(*name))
    {
        return Err("NPUE embedding options require --embed-model".into());
    }
    if !opts.contains_key("--mock") && !opts.contains_key("--model-dir")
        && (cfg.model_dir.is_none() || opts.contains_key("--models-dir") || opts.contains_key("--image-config")) {
        return multi_model::serve(opts, cfg);
    }
    if ["--models-dir", "--image-config", "--keep-alive", "--queue-timeout"].iter().any(|k| opts.contains_key(*k)) {
        return Err("multi-model options cannot be combined with --model-dir or --mock".into());
    }
    // Preserve PHLEGM_MODEL_DIR as the single-model selector too.
    let mut opts = opts;
    if let Some(dir) = cfg.model_dir.as_ref().filter(|_| !opts.contains_key("--model-dir")) {
        opts.insert("--model-dir".into(), dir.to_string_lossy().into_owned());
    }
    let settings = model_settings(&opts)?;
    cfg.default_max_tokens = settings.usize("max_tokens");
    cfg.defaults = GenDefaults::from_settings(&settings)?;
    if opts.contains_key("--mock") {
        if opts.contains_key("--turbo") {
            return Err("--turbo requires the NPU backend; cannot combine with --mock".into());
        }
        cfg.backend_name = "mock".into();
        return server::serve(Box::new(MockBackend::new()), cfg);
    }
    let npu = npu_options(&opts, &settings)?;
    // Load before binding the port. A missing template must fail startup rather
    // than silently sending placeholder IDs to a real model.
    Tokenizer::load(&npu.model_dir)?;
    cfg.model_id = npu
        .model_dir
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or("local-model")
        .into();
    cfg.model_dir = Some(npu.model_dir.clone());
    cfg.backend_name = "npu".into();
    let backend = NpuBackend::load(npu)?;
    server::serve(Box::new(backend), cfg)
}

/// `phlegm config`: OpenFlowLM's `oflm config` show / set / unset over the same two files.
fn config(args: &[String]) -> Result<(), String> {
    let (sub, rest) = args.split_first().ok_or("usage: phlegm config show|set|unset|list ...")?;
    let opts = flags(rest)?;
    const ALLOWED: &[&str] = &["--model-dir", "--config-model", "--config-key", "--config-value", "--json"];
    if let Some(k) = opts.keys().find(|k| !ALLOWED.contains(&k.as_str())) {
        return Err(format!("unknown config option {k}"));
    }
    let mut cfg = Config::load()?;
    for w in &cfg.warnings {
        eprintln!("phlegm: {w}");
    }
    let dir = opts.get("--model-dir").map(PathBuf::from);
    let named = opts.get("--config-model").map(String::as_str);
    let tag = cfg.model_ref(named, dir.as_deref())?;
    let registry = cfg
        .shipped_path
        .as_ref()
        .map_or("built in (phlegm-core/config/model_list.json)".to_string(), |p| p.display().to_string());
    let user_file = format!(
        "{}{}",
        cfg.user_path.display(),
        if cfg.user_path.exists() { "" } else { " (absent)" }
    );
    match sub.as_str() {
        "show" => {
            // What run and serve would use without flags (env vars included).
            let r = cfg.resolve_with(tag.as_deref(), dir.as_deref(), &HashMap::new(), &|k| std::env::var(k).ok())?;
            if opts.contains_key("--json") {
                let settings: serde_json::Map<String, serde_json::Value> = r
                    .values
                    .iter()
                    .map(|(k, (v, src))| (k.clone(), serde_json::json!({"value": v, "source": src.name()})))
                    .collect();
                let out = serde_json::json!({
                    "paths": {"registry": registry, "settings": cfg.user_path},
                    "model": tag, "model_dir": dir, "settings": settings,
                });
                println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
            } else {
                println!("registry  {registry}");
                println!("settings  {user_file}");
                match (&tag, &dir) {
                    (Some(t), _) => println!("model     {t}"),
                    (None, Some(d)) => println!("model     {} (not in the registry)", d.display()),
                    (None, None) => println!("model     (none: the defaults every model starts from)"),
                }
                for (k, (v, src)) in &r.values {
                    println!("  {k:<20} {:<10} ({})", v.to_string(), src.name());
                }
            }
            Ok(())
        }
        "list" => {
            for (t, e) in cfg.tags() {
                let name = e.get("name").and_then(serde_json::Value::as_str).unwrap_or("");
                let sampling = e.get("sampling").map(|s| s.to_string()).unwrap_or_default();
                println!("{t:<28} {name:<32} {sampling}");
            }
            Ok(())
        }
        "set" | "unset" => {
            if dir.is_some() && named.is_none() && tag.is_none() {
                return Err("that model directory is not in the registry; add it under \"models\" in \
                            settings.json (its \"name\" the directory's name) or pass --config-model"
                    .into());
            }
            let key = required(&opts, "--config-key")?;
            if sub == "set" {
                let def = cfg.def(&key).ok_or_else(|| format!("unknown setting {key:?}"))?;
                let value = def.parse(&required(&opts, "--config-value")?)?;
                cfg.set_user(tag.as_deref(), &key, value)?;
            } else if !cfg.unset_user(tag.as_deref(), &key)? {
                println!("{key} was not set{}", tag.as_ref().map(|t| format!(" for {t}")).unwrap_or_default());
                return Ok(());
            }
            cfg.save_user()?;
            println!("{} {key}{} in {}", if sub == "set" { "set" } else { "unset" },
                     tag.as_ref().map(|t| format!(" for {t}")).unwrap_or_default(), cfg.user_path.display());
            Ok(())
        }
        other => Err(format!("unknown config command {other:?} (show, set, unset, list)")),
    }
}

fn image_run(args: &[String]) -> Result<(), String> {
    let opts = flags(args)?;
    const ALLOWED: &[&str] = &["--config", "--prompt", "--out", "--model",
        "--negative-prompt", "--size", "--steps", "--guidance", "--seed", "--image",
        "--projected-conditioning"];
    for key in opts.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("unknown image option {key}"));
        }
    }
    let cfg = ImageConfig::load(&PathBuf::from(required(&opts, "--config")?))?;
    let out = PathBuf::from(required(&opts, "--out")?);
    let out = if out.is_absolute() { out } else {
        std::env::current_dir().map_err(|e| e.to_string())?.join(out)
    };
    let request = image_request(&opts)?;
    let path = image::generate(&cfg, &request, &out)?;
    println!("{}", path.display());
    Ok(())
}

fn image_request(opts: &HashMap<String, String>) -> Result<ImageRequest, String> {
    Ok(ImageRequest {
        prompt: required(opts, "--prompt")?,
        model: opts.get("--model").cloned(),
        negative_prompt: opts.get("--negative-prompt").cloned().unwrap_or_default(),
        size: opts.get("--size").cloned().unwrap_or_else(|| "512x512".into()),
        steps: opts.get("--steps").map(|v| v.parse()
            .map_err(|_| "invalid --steps".to_string())).transpose()?,
        guidance_scale: opts.get("--guidance").map(|v| v.parse()
            .map_err(|_| "invalid --guidance".to_string())).transpose()?,
        seed: opts.get("--seed").map(|v| v.parse()
            .map_err(|_| "invalid --seed".to_string())).unwrap_or(Ok(41))?,
        n: 1,
        response_format: "b64_json".into(),
        // --image REF edits REF instead of generating from text alone.
        image: opts.get("--image").map(|p| std::fs::canonicalize(p)
            .map_err(|e| format!("reading --image {p}: {e}"))).transpose()?,
        projected_conditioning: opts.get("--projected-conditioning").map(|p| std::fs::canonicalize(p)
            .map_err(|e| format!("reading --projected-conditioning {p}: {e}"))).transpose()?,
    })
}

fn serve_images(args: &[String]) -> Result<(), String> {
    let opts = flags(args)?;
    for key in opts.keys() {
        if !["--config", "--host", "--port", "--api-key", "--allowed-origins", "--keep-alive", "--queue-timeout"].contains(&key.as_str()) {
            return Err(format!("unknown image server option {key}"));
        }
    }
    let path = PathBuf::from(required(&opts, "--config")?);
    let image = ImageConfig::load(&path)?;
    let model = server::models::InstalledModel { id: image.model_id().into(), path, kind: server::models::ModelKind::Image };
    let mut cfg = ServerConfig::from_env();
    cfg.host = opts.get("--host").cloned().unwrap_or(cfg.host);
    cfg.port = opts.get("--port").map(|v| v.parse().map_err(|_| "invalid --port".to_string())).unwrap_or(Ok(52626))?;
    if let Some(key) = opts.get("--api-key") {
        if key.is_empty() { return Err("--api-key must not be empty".into()); }
        cfg.api_key = Some(key.clone());
    }
    if let Some(origins) = opts.get("--allowed-origins") { cfg.allowed_origins = origins.clone(); }
    multi_model::start(vec![model], opts, cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("bench") if args.get(1).is_some_and(|op| op == "transcribe") => {
            flags(&args[2..]).and_then(|opts| asr::bench(&opts))
        }
        Some("bench") => bench::command(&args[1..]),
        Some("run") => run(&args[1..]),
        Some("serve") => serve(&args[1..]),
        Some("image") => image_run(&args[1..]),
        Some("serve-images") => serve_images(&args[1..]),
        Some("config") => config(&args[1..]),
        Some("version") | Some("--version") => {
            println!("phlegm {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => Err(USAGE.into()),
    };
    if let Err(e) = result {
        eprintln!("phlegm: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_mode_rejects_a_second_backend_before_loading() {
        for extra in [vec!["--mock", "--embed-model", "model"], vec!["--model-dir", "chat", "--embed-model", "model"]] {
            let args: Vec<String> = extra.into_iter().map(str::to_owned).collect();
            assert!(serve(&args).unwrap_err().contains("embedding model alone"));
        }
    }

    #[test]
    fn image_conditioning_path_is_resolved_before_dispatch() {
        let path = std::env::current_exe().unwrap();
        let opts = flags(&["--prompt".into(), "fox".into(), "--projected-conditioning".into(),
                           path.to_string_lossy().into_owned()]).unwrap();
        let request = image_request(&opts).unwrap();
        assert_eq!(request.projected_conditioning, Some(std::fs::canonicalize(path).unwrap()));
        assert!(request.image.is_none());
        let mut missing = opts;
        missing.insert("--projected-conditioning".into(),
                       std::env::temp_dir().join(format!("missing-conditioning-{}", std::process::id()))
                           .to_string_lossy().into_owned());
        assert!(image_request(&missing).err().unwrap().contains("reading --projected-conditioning"));
    }

    #[test]
    fn turbo_is_a_boolean_and_cannot_silently_select_mock() {
        assert!(flags(&["--turbo".into()]).unwrap().contains_key("--turbo"));
        assert!(flags(&["--turbo".into(), "--turbo".into()]).is_err());
        assert!(serve(&["--mock".into(), "--turbo".into()]).unwrap_err().contains("cannot combine"));
        let mut map = HashMap::from([
            ("--model-dir".into(), "model".into()),
            ("--kernels".into(), "kernels".into()),
            ("--bridge".into(), std::env::current_exe().unwrap().to_string_lossy().into_owned()),
            ("--turbo".into(), "true".into()),
        ]);
        let resolve = |map: &HashMap<String, String>| {
            Config::with_user(serde_json::json!({}), PathBuf::from("/nonexistent/settings.json"))
                .resolve_with(None, None, map, &|_| None)
                .unwrap()
        };
        assert_eq!(npu_options(&map, &resolve(&map)).unwrap().prefill_route, "auto");
        assert_eq!(npu_options(&map, &resolve(&map)).unwrap().context_capacity, 32768);
        map.insert("--prefill-route".into(), "block".into());
        map.insert("--max-ctx".into(), "8192".into());
        assert_eq!(npu_options(&map, &resolve(&map)).unwrap().prefill_route, "block");
        assert_eq!(npu_options(&map, &resolve(&map)).unwrap().context_capacity, 8192);
        assert!(flags(&["--json".into()]).unwrap().contains_key("--json"));
    }
}
