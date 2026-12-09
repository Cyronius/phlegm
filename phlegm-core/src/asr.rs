//! Whisper transcription over the resident native worker's PCM protocol.
use crate::{
    npu_lock::NpuLock,
    server::{self, ServerConfig},
};
use flate2::{Compression, write::ZlibEncoder};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};
use tiny_http::{Method, Request};

const SAMPLE_RATE: usize = 16_000;
const MAX_PCM_BYTES: usize = 2 * SAMPLE_RATE * 3600;
const MAX_UPLOAD_BYTES: usize = 128 * 1024 * 1024;
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;
const MAX_PROMPT_TOKENS: usize = 448 / 2 - 1;
const WORKER_TIMEOUT: Duration = Duration::from_secs(600);

pub fn parse_temperature(raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .ok()
        .filter(|x| (0.0..=1.0).contains(x))
        .ok_or_else(|| "temperature must be a number from 0 to 1".into())
}

#[derive(Clone, Copy, Default)]
enum Temperature {
    #[default]
    Greedy,
    Adaptive(u32),
    Fixed(f64),
}

#[derive(Default)]
struct DecodeOptions {
    word_timestamps: bool,
    temperature: Temperature,
}

#[derive(Deserialize)]
struct WindowCandidate {
    tokens: Vec<u32>,
    mean_logprob: f64,
    no_speech_probability: f64,
}

impl WindowCandidate {
    fn decision(&self, tokenizer: &tokenizers::Tokenizer) -> Result<&'static str, String> {
        const LOGPROB_THRESHOLD: f64 = -1.0;
        if self.no_speech_probability > 0.6 && self.mean_logprob <= LOGPROB_THRESHOLD {
            return Ok("skip");
        }
        if self.mean_logprob < LOGPROB_THRESHOLD {
            return Ok("retry");
        }
        let text = tokenizer
            .decode(&self.tokens, true)
            .map_err(|err| err.to_string())?;
        let text = text.trim().as_bytes();
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(text).map_err(|err| err.to_string())?;
        let compressed = encoder.finish().map_err(|err| err.to_string())?;
        Ok(if text.len() as f64 > 2.4 * compressed.len() as f64 {
            "retry"
        } else {
            "accept"
        })
    }
}

struct Worker {
    child: Child,
    input: ChildStdin,
    replies: Receiver<Result<String, String>>,
}

impl Worker {
    fn spawn(
        executable: &Path,
        model: &Path,
        kernels: &Path,
        threads: usize,
    ) -> Result<Self, String> {
        let mut command = Command::new(executable);
        command
            .args([model, kernels])
            .env("OMP_NUM_THREADS", threads.to_string())
            .env("OW_OMP_THREADS", threads.to_string())
            .env("OMP_WAIT_POLICY", "PASSIVE")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        crate::bench::reference::die_with_parent(&mut command);
        let mut child = command
            .spawn()
            .map_err(|err| format!("starting Whisper worker: {err}"))?;
        let input = child.stdin.take().expect("piped stdin");
        let output = child.stdout.take().expect("piped stdout");
        let (send, replies) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut line = String::new();
                let result = match (&mut reader)
                    .take(MAX_REPLY_BYTES as u64 + 1)
                    .read_line(&mut line)
                {
                    Ok(0) => break,
                    Ok(_) if line.ends_with('\n') && line.len() <= MAX_REPLY_BYTES => Ok(line),
                    Ok(_) => Err("incomplete or oversized Whisper worker response".into()),
                    Err(err) => Err(format!("reading Whisper worker: {err}")),
                };
                let failed = result.is_err();
                if send.send(result).is_err() || failed {
                    break;
                }
            }
        });
        let worker = Self {
            child,
            input,
            replies,
        };
        if worker.receive(WORKER_TIMEOUT)?.trim_end() != "PHLEGM_READY" {
            return Err("invalid Whisper worker startup response".into());
        }
        Ok(worker)
    }

    fn receive(&self, timeout: Duration) -> Result<String, String> {
        let line = self
            .replies
            .recv_timeout(timeout)
            .map_err(|err| format!("waiting for Whisper worker: {err}"))??;
        if let Some(message) = line.strip_prefix("PHLEGM_ERROR ") {
            return Err(message.trim_end().into());
        }
        Ok(line)
    }

    fn transcribe(
        &mut self,
        pcm: &[u8],
        language: &str,
        prompt: &[u32],
        options: DecodeOptions,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<Transcript, String> {
        use std::fmt::Write as _;
        let mut header = format!("{} {language}", pcm.len() / 2);
        if options.word_timestamps {
            header.push_str(" align");
        }
        match options.temperature {
            Temperature::Greedy => (),
            Temperature::Adaptive(token) => {
                write!(header, " temp=0 nospeech={token}").expect("writing to a string");
            }
            Temperature::Fixed(value) => {
                write!(header, " temp={value:e}").expect("writing to a string");
            }
        }
        for id in prompt {
            write!(header, " {id}").expect("writing to a string");
        }
        writeln!(self.input, "{header}")
            .and_then(|_| self.input.write_all(pcm))
            .and_then(|_| self.input.flush())
            .map_err(|err| format!("sending audio to Whisper: {err}"))?;
        let deadline = Instant::now() + WORKER_TIMEOUT;
        loop {
            let response = self.receive(deadline.saturating_duration_since(Instant::now()))?;
            if let Some(data) = response.strip_prefix("PHLEGM_RESULT ") {
                return serde_json::from_str(data)
                    .map_err(|err| format!("decoding Whisper worker response: {err}"));
            }
            let candidate = response
                .strip_prefix("PHLEGM_WINDOW ")
                .filter(|_| matches!(options.temperature, Temperature::Adaptive(_)))
                .ok_or("invalid Whisper worker response")?;
            let window: WindowCandidate = serde_json::from_str(candidate)
                .map_err(|err| format!("decoding Whisper window: {err}"))?;
            let decision = window.decision(tokenizer)?;
            writeln!(self.input, "{decision}")
                .and_then(|_| self.input.flush())
                .map_err(|err| format!("sending Whisper window decision: {err}"))?;
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Deserialize)]
pub struct Transcript {
    pub tokens: Vec<u32>,
    segments: Vec<Segment>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    token_timings: Vec<[usize; 2]>,
    #[serde(default)]
    pub profile: Value,
}

#[derive(Deserialize)]
struct Segment {
    begin_sample: usize,
    end_sample: usize,
    begin_token: usize,
    end_token: usize,
}

pub struct Whisper {
    worker: Option<Worker>,
    lock: NpuLock,
    executable: PathBuf,
    model: PathBuf,
    kernels: PathBuf,
    threads: usize,
    tokenizer: tokenizers::Tokenizer,
    languages: HashSet<String>,
    prompt_eos: Option<u32>,
}

impl Whisper {
    pub fn load(
        executable: PathBuf,
        model: PathBuf,
        kernels: PathBuf,
        threads: usize,
    ) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(model.join("tokenizer.json"))
            .map_err(|err| format!("loading Whisper tokenizer: {err}"))?;
        let config_text = std::fs::read(model.join("generation_config.json"))
            .map_err(|err| format!("reading Whisper generation config: {err}"))?;
        let config: Value = serde_json::from_slice(&config_text)
            .map_err(|err| format!("reading Whisper generation config: {err}"))?;
        let languages = config
            .get("lang_to_id")
            .and_then(Value::as_object)
            .ok_or("Whisper generation config lacks lang_to_id")?
            .keys()
            .filter_map(|key| {
                key.strip_prefix("<|")
                    .and_then(|code| code.strip_suffix("|>"))
            })
            .map(str::to_owned)
            .collect();
        let prompt_eos = config
            .get("prev_sot_token_id")
            .and_then(Value::as_u64)
            .and_then(|_| tokenizer.token_to_id("<|endoftext|>"));
        let lock = NpuLock::acquire("phlegm Whisper")?;
        let worker = Worker::spawn(&executable, &model, &kernels, threads)?;
        Ok(Self {
            worker: Some(worker),
            lock,
            executable,
            model,
            kernels,
            threads,
            tokenizer,
            languages,
            prompt_eos,
        })
    }

    pub fn check_language(&self, language: &str) -> Result<(), String> {
        if language != "auto" && !self.languages.contains(language) {
            return Err(format!("unsupported Whisper language code {language:?}"));
        }
        Ok(())
    }

    pub fn prompt_tokens(&self, prompt: &str) -> Result<Vec<u32>, String> {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            return Ok(Vec::new());
        }
        let eos = self
            .prompt_eos
            .ok_or("this Whisper model has no prompt token configuration")?;
        let encoded = self
            .tokenizer
            .encode(format!(" {prompt}"), false)
            .map_err(|err| format!("encoding Whisper prompt: {err}"))?;
        let tokens = encoded.get_ids();
        if tokens.len() > MAX_PROMPT_TOKENS {
            return Err(format!("Whisper prompt exceeds {MAX_PROMPT_TOKENS} tokens"));
        }
        if tokens.iter().any(|&id| id >= eos) {
            return Err("Whisper prompt must contain ordinary text tokens only".into());
        }
        Ok(tokens.to_vec())
    }

    pub fn transcribe(
        &mut self,
        pcm: &[u8],
        language: &str,
        prompt: &[u32],
    ) -> Result<Transcript, String> {
        self.transcribe_with_options(pcm, language, prompt, DecodeOptions::default())
    }

    pub fn transcribe_at_temperature(
        &mut self,
        pcm: &[u8],
        language: &str,
        prompt: &[u32],
        temperature: Option<f64>,
    ) -> Result<Transcript, String> {
        let temperature = self.temperature(temperature)?;
        self.transcribe_with_options(
            pcm,
            language,
            prompt,
            DecodeOptions {
                word_timestamps: false,
                temperature,
            },
        )
    }

    fn temperature(&self, value: Option<f64>) -> Result<Temperature, String> {
        match value {
            None => Ok(Temperature::Greedy),
            Some(0.0) => self
                .tokenizer
                .token_to_id("<|nospeech|>")
                .map(Temperature::Adaptive)
                .ok_or_else(|| "this Whisper model lacks a no-speech token".into()),
            Some(value) if (0.0..=1.0).contains(&value) => Ok(Temperature::Fixed(value)),
            Some(_) => Err("temperature must be a number from 0 to 1".into()),
        }
    }

    fn transcribe_with_options(
        &mut self,
        pcm: &[u8],
        language: &str,
        prompt: &[u32],
        options: DecodeOptions,
    ) -> Result<Transcript, String> {
        self.check_language(language)?;
        if pcm.is_empty() || pcm.len() > MAX_PCM_BYTES || pcm.len() % 2 != 0 {
            return Err("expected up to one hour of non-empty 16 kHz PCM16 audio".into());
        }
        self.lock.ensure_held()?;
        if self.worker.is_none() {
            self.worker = Some(Worker::spawn(
                &self.executable,
                &self.model,
                &self.kernels,
                self.threads,
            )?);
        }
        let result = self.worker.as_mut().expect("worker started").transcribe(
            pcm,
            language,
            prompt,
            options,
            &self.tokenizer,
        );
        if result.is_err() {
            self.worker.take();
        }
        result
    }

    pub fn text(&self, tokens: &[u32]) -> Result<String, String> {
        self.tokenizer
            .decode(tokens, true)
            .map(|text| text.trim().into())
            .map_err(|err| err.to_string())
    }

    fn verbose(
        &self,
        transcript: &Transcript,
        duration_samples: usize,
        segments: bool,
        words: bool,
    ) -> Result<Value, String> {
        let mut response = json!({
            "task": "transcribe",
            "language": transcript.language,
            "duration": as_seconds(duration_samples),
            "text": self.text(&transcript.tokens)?,
        });
        let mut segment_results = Vec::new();
        let mut word_results = Vec::new();
        let by_unicode = matches!(
            transcript.language.as_deref(),
            Some("zh" | "ja" | "th" | "lo" | "my" | "yue")
        );
        for (id, segment) in transcript.segments.iter().enumerate() {
            let positions = segment.begin_token..segment.end_token;
            let tokens = transcript
                .tokens
                .get(positions.clone())
                .ok_or("invalid Whisper segment")?;
            if segments {
                segment_results.push(json!({
                    "id": id,
                    "start": as_seconds(segment.begin_sample),
                    "end": as_seconds(segment.end_sample),
                    "text": self.text(tokens)?,
                    "tokens": tokens,
                }));
            }
            if words {
                let timings = transcript
                    .token_timings
                    .get(positions)
                    .ok_or("missing Whisper word alignment")?;
                word_results.extend(word_spans(&self.tokenizer, tokens, timings, by_unicode)?);
            }
        }
        if segments {
            response["segments"] = json!(segment_results);
        }
        if words {
            response["words"] = json!(word_results);
        }
        Ok(response)
    }

    fn subtitles(&self, segments: &[Segment], tokens: &[u32], vtt: bool) -> Result<String, String> {
        let mut out = if vtt {
            "WEBVTT\n\n".to_string()
        } else {
            String::new()
        };
        for (index, segment) in segments.iter().enumerate() {
            let text = self.text(
                tokens
                    .get(segment.begin_token..segment.end_token)
                    .ok_or("invalid Whisper segment")?,
            )?;
            if segment.end_sample < segment.begin_sample {
                return Err("invalid Whisper segment time range".into());
            }
            let begin = timestamp(segment.begin_sample, vtt);
            let end = timestamp(segment.end_sample, vtt);
            use std::fmt::Write as _;
            if !vtt {
                writeln!(out, "{}", index + 1).unwrap();
            }
            writeln!(out, "{begin} --> {end}\n{text}\n").unwrap();
        }
        Ok(out)
    }

    fn healthy(&mut self) -> bool {
        if self
            .worker
            .as_mut()
            .is_some_and(|worker| matches!(worker.child.try_wait(), Ok(None)))
        {
            return true;
        }
        self.worker.take();
        false
    }
}

fn as_seconds(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

fn word_spans(
    tokenizer: &tokenizers::Tokenizer,
    tokens: &[u32],
    timings: &[[usize; 2]],
    by_unicode: bool,
) -> Result<Vec<Value>, String> {
    type Word = (String, usize, usize);
    const OPENS: &str = "\"'“‘¿¡([{《「『";
    const CLOSES: &str = "\"'.。,，!！?？:：;；)]}、”’》」』٪،؟۔…";
    let mut words: Vec<Word> = Vec::new();
    let mut opener: Option<Word> = None;
    let mut whitespace = false;
    let mut first = 0;
    for end in 1..=tokens.len() {
        // A ByteLevel vocabulary can split one UTF-8 character across tokens.
        let raw = tokenizer
            .decode(&tokens[first..end], true)
            .map_err(|err| err.to_string())?;
        if raw.contains('\u{fffd}') && end < tokens.len() {
            continue;
        }
        let begin_sample = timings[first][0];
        let end_sample = timings[end - 1][1];
        first = end;
        let text = raw.trim();
        if text.is_empty() {
            whitespace = true;
            continue;
        }
        let leads = whitespace || raw.starts_with(char::is_whitespace);
        whitespace = raw.ends_with(char::is_whitespace);
        if (leads || words.is_empty() || by_unicode) && text.chars().all(|ch| OPENS.contains(ch)) {
            let prefix = opener.get_or_insert_with(|| (String::new(), begin_sample, end_sample));
            prefix.0.push_str(text);
            prefix.2 = end_sample;
        } else if let Some((mut prefix, start, _)) = opener.take() {
            prefix.push_str(text);
            words.push((prefix, start, end_sample));
        } else if let Some(last) = words
            .last_mut()
            .filter(|_| (!by_unicode && !leads) || text.chars().all(|ch| CLOSES.contains(ch)))
        {
            last.0.push_str(text);
            last.2 = end_sample;
        } else {
            words.push((text.to_owned(), begin_sample, end_sample));
        }
    }
    words.extend(opener);
    Ok(words
        .into_iter()
        .map(|(word, start, end)| json!({"word": word, "start": as_seconds(start), "end": as_seconds(end)}))
        .collect())
}

fn timestamp(samples: usize, vtt: bool) -> String {
    let ms = samples / (SAMPLE_RATE / 1000);
    let separator = if vtt { '.' } else { ',' };
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

pub fn decode_audio(audio: Vec<u8>) -> Result<Vec<u8>, String> {
    if audio.is_empty() || audio.len() > MAX_UPLOAD_BYTES {
        return Err("audio file must be non-empty and at most 128 MiB".into());
    }
    let mut command = Command::new("ffmpeg");
    command
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            "-t",
            "3600.001",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    crate::bench::reference::die_with_parent(&mut command);
    let mut child = command
        .spawn()
        .map_err(|err| format!("starting FFmpeg: {err}"))?;
    let mut input = child.stdin.take().expect("piped stdin");
    let writer = thread::spawn(move || input.write_all(&audio));
    let output = child.wait_with_output();
    let _ = writer.join();
    let output = output.map_err(|err| format!("waiting for FFmpeg: {err}"))?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err("FFmpeg could not decode a non-empty audio stream".into());
    }
    if output.stdout.len() > MAX_PCM_BYTES {
        return Err("audio exceeds one hour".into());
    }
    Ok(output.stdout)
}

struct Form {
    file: Vec<u8>,
    language: String,
    format: String,
    prompt: String,
    timestamp_segments: bool,
    timestamp_words: bool,
    temperature: Option<f64>,
}

fn parse_form(content_type: &str, body: &[u8], model: &str) -> Result<Form, String> {
    if !content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return Err("expected multipart/form-data".into());
    }
    let mut seen = HashSet::new();
    let mut file = None;
    let mut model_selected = false;
    let mut language = "auto".to_string();
    let mut format = "json".to_string();
    let mut prompt = String::new();
    let mut temperature = None;
    let mut granularities = HashSet::new();
    for (name, is_file, bytes) in crate::image::multipart(content_type, body)? {
        if name == "timestamp_granularities[]" {
            let value = String::from_utf8(bytes).map_err(|_| "invalid timestamp granularity")?;
            if !["segment", "word"].contains(&value.as_str()) || !granularities.insert(value) {
                return Err(
                    "timestamp granularities must be unique values of segment or word".into(),
                );
            }
            continue;
        }
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate field {name}"));
        }
        if name == "file" && is_file {
            file = Some(bytes);
            continue;
        }
        let value = String::from_utf8(bytes).map_err(|_| format!("field {name} must be UTF-8"))?;
        match name.as_str() {
            "model" if value == model => model_selected = true,
            "model" => return Err(format!("unknown transcription model {value:?}")),
            "language" => language = value,
            "prompt" => prompt = value,
            "response_format"
                if ["json", "text", "srt", "vtt", "verbose_json"].contains(&value.as_str()) =>
            {
                format = value
            }
            "response_format" => {
                return Err("response_format must be json, text, srt, vtt or verbose_json".into());
            }
            "temperature" => temperature = Some(parse_temperature(&value)?),
            _ => return Err(format!("unsupported transcription field {name:?}")),
        }
    }
    if !model_selected {
        return Err("missing transcription model".into());
    }
    if !granularities.is_empty() && format != "verbose_json" {
        return Err("timestamp granularities require verbose_json".into());
    }
    Ok(Form {
        file: file.ok_or("missing transcription file")?,
        language,
        format,
        prompt,
        timestamp_segments: granularities.is_empty() || granularities.contains("segment"),
        timestamp_words: granularities.contains("word"),
        temperature,
    })
}

pub fn serve(mut whisper: Whisper, cfg: ServerConfig) -> Result<(), String> {
    let listener = server::bind(&cfg)?;
    println!("phlegm Whisper server on http://{}:{}", cfg.host, cfg.port);
    for request in listener.incoming_requests() {
        handle(request, &mut whisper, &cfg);
    }
    Ok(())
}

fn handle(mut request: Request, whisper: &mut Whisper, cfg: &ServerConfig) {
    let error = |request, status, kind, message: String| {
        server::respond_json(
            request,
            status,
            &json!({"error": {"type": kind, "message": message}}),
        )
    };
    if !server::authorize(&request, cfg) {
        return error(
            request,
            401,
            "authentication_error",
            "Invalid API key".into(),
        );
    }
    match (request.method(), request.url()) {
        (Method::Options, _) => return server::respond_json(request, 200, &json!({})),
        (Method::Get, "/health") => {
            let healthy = whisper.healthy();
            return server::respond_json(
                request,
                if healthy { 200 } else { 503 },
                &json!({"status": if healthy { "ok" } else { "unavailable" }, "backend": "native-npu-whisper"}),
            );
        }
        (Method::Get, "/v1/models") => {
            return server::respond_json(
                request,
                200,
                &json!({"object": "list", "data": [{"object": "model", "id": cfg.model_id}]}),
            );
        }
        (Method::Post, "/v1/audio/transcriptions") => (),
        _ => return error(request, 404, "not_found", "unknown path".into()),
    }
    let limit = MAX_UPLOAD_BYTES + 64 * 1024;
    if request.body_length().is_some_and(|length| length > limit) {
        return error(
            request,
            413,
            "invalid_request_error",
            "audio upload exceeds 128 MiB".into(),
        );
    }
    let content_type = request
        .headers()
        .iter()
        .find(|header| header.field.equiv("Content-Type"))
        .map(|header| header.value.as_str().to_owned())
        .unwrap_or_default();
    let mut body = Vec::new();
    if request
        .as_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut body)
        .is_err()
        || body.len() > limit
    {
        return error(
            request,
            413,
            "invalid_request_error",
            "audio upload exceeds 128 MiB".into(),
        );
    }
    let Form {
        file,
        language,
        format,
        prompt,
        timestamp_segments,
        timestamp_words,
        temperature,
    } = match parse_form(&content_type, &body, &cfg.model_id) {
        Ok(form) => form,
        Err(message) => return error(request, 400, "invalid_request_error", message),
    };
    let temperature = match whisper.temperature(temperature) {
        Ok(temperature) => temperature,
        Err(message) => return error(request, 400, "invalid_request_error", message),
    };
    drop(body);
    let prompt_tokens = match whisper.prompt_tokens(&prompt) {
        Ok(tokens) => tokens,
        Err(message) => return error(request, 400, "invalid_request_error", message),
    };
    let pcm = match whisper
        .check_language(&language)
        .and_then(|_| decode_audio(file))
    {
        Ok(pcm) => pcm,
        Err(message) => return error(request, 400, "invalid_request_error", message),
    };
    let result = match whisper.transcribe_with_options(
        &pcm,
        &language,
        &prompt_tokens,
        DecodeOptions {
            word_timestamps: timestamp_words,
            temperature,
        },
    ) {
        Ok(result) => result,
        Err(message) => return error(request, 503, "transcription_error", message),
    };
    if format == "verbose_json" {
        return match whisper.verbose(&result, pcm.len() / 2, timestamp_segments, timestamp_words) {
            Ok(response) => server::respond_json(request, 200, &response),
            Err(message) => error(request, 503, "transcription_error", message),
        };
    }
    let rendered = match format.as_str() {
        "srt" | "vtt" => whisper.subtitles(&result.segments, &result.tokens, format == "vtt"),
        _ => whisper.text(&result.tokens),
    };
    match rendered {
        Ok(text) if format == "json" => server::respond_json(request, 200, &json!({"text": text})),
        Ok(text) => server::respond_data(
            request,
            200,
            text.into_bytes(),
            if format == "vtt" {
                "text/vtt; charset=utf-8"
            } else {
                "text/plain; charset=utf-8"
            },
        ),
        Err(message) => error(request, 503, "transcription_error", message),
    }
}
