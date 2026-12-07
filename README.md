# phlegm

**Open kernels and an open runtime for running LLMs on the AMD Ryzen AI (XDNA2) NPU.**

phlegm started as a fix for FastFlowLM, which silently skips the full-attention block of a pruned Qwen3.6 model and
outputs garbage. It went on to replace FastFlowLM's closed NPU kernels with open ones, written with the IRON /
mlir-aie toolchain. Those kernels now run whole models on the NPU, through Phlegm's C++ engine, derived from openflowlm-next.

> **Status (2026-11-10):** The in-tree engine stays C++; Rust owns the CLI, server, tokenizer, sampling and tray.
> CLI/server generation is connected to the resident C++ bridge. Local Llama 3.2 1B NPU generation and experimental kernels have hardware evidence; other models and HTTP performance still need acceptance. Tray model flows remain pending.

## Layout

| dir | what | state |
|---|---|---|
| [`phlegm-core/`](phlegm-core/) | Rust runtime support: tokenizer, sampler, OpenAI server, XRT bindings and resident C++ engine adapter | C++ bridge connected to CLI and server |
| [`phlegm-cli/`](phlegm-cli/) | The `phlegm` command: `run`, `serve`, `bench` | real C++ inference path for run/serve/bench; model onboarding pending |
| [`phlegm-tray/`](phlegm-tray/) | Windows tray app (Tauri v2): model library, downloads, chat, a local OpenAI endpoint | tray icon and window only |
| [`open-kernels/`](https://github.com/Cyronius/open-kernels) | Git submodule: the open AIE kernels and recipes, the C++ engine (`src/open_qwen36/`), `npu_offload/`, the decode-flow viz, and their specs (`OPEN-*`, `VIZ-*`) | working; see its README |
| [`website/`](website/) | The project site (Astro + Starlight), for GitHub Pages | skeleton |
| [`xdna-dump/`](xdna-dump/) | What we know about the XDNA2 NPU, its toolchain and FastFlowLM, plus the tools that found it | raw sources; synthesis pending |

The kernels and the C++ engine live in their own repository, [open-kernels](https://github.com/Cyronius/open-kernels),
mounted here as a submodule. Clone with `git clone --recurse-submodules`, or run `git submodule update --init` after
a plain clone. openflowlm-next (https://github.com/Atomic-Germ/openflowlm-next) has the same paths;
`open-kernels/open_kernels/UPSTREAM.md` records what moves between the two.

## Whisper transcription on Linux

Build `phlegm-cli` and the matching `phlegm-whisper-worker` from the
`open-kernels` submodule. Follow `open-kernels/specs/open-engine/whisper-v3-turbo.md`
to prepare the GGUF model directory and export its resident NPU kernels.
Install FFmpeg and place the worker beside the CLI, or pass `--asr-worker PATH`.
The CLI looks for kernels in `MODEL_DIR/open_kernels` by default.

```sh
phlegm run --asr-model MODEL_DIR --audio clip.wav
phlegm bench transcribe --asr-model MODEL_DIR --audio clip.wav --runs 3
phlegm serve --asr-model MODEL_DIR --asr-model-name whisper-v3-turbo --port 52749
curl http://127.0.0.1:52749/v1/audio/transcriptions \
  -F model=whisper-v3-turbo -F file=@clip.wav \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

The benchmark reports warm inference separately from media decoding and
worker startup. The resident package runs model inference on the NPU.
Phlegm handles media decoding, tokenization and request scheduling on the host.

## Building

Rust (stable) and MSVC on Windows:

```sh
cargo build                          # phlegm-core + phlegm-cli
cargo run -p phlegm-cli -- serve --mock  # hardware-free demo on :52625
```

On a Windows NPU machine, build the [resident engine bridge](benchmarks/reference/README.md),
then run a model with its matching open-kernel set:

```powershell
phlegm run --model-dir C:/models/my-model --kernels C:/kernels/my-model `
  --bridge target/reference-bench/phlegm-reference-bench.exe --prompt "Hello"
phlegm serve --model-dir C:/models/my-model --kernels C:/kernels/my-model `
  --bridge target/reference-bench/phlegm-reference-bench.exe
```

Both take the model's runtime defaults (sampling, thinking, context, prefill route) from the
shipped registry `phlegm-core/config/model_list.json` under your `~/.config/phlegm/settings.json`;
`phlegm config show --model-dir DIR` prints them and where each comes from, `phlegm config set`
overrides one, and every flag and request field still wins (SERVER-SETTINGS in
[specs/server/spec.md](specs/server/spec.md)).

Open `http://127.0.0.1:52625/` while `phlegm serve` is running to use the built-in chat;
enter the API key there if one is configured.

`phlegm serve --mock` explicitly selects the hardware-free demo. The model needs
`tokenizer.json`, `tokenizer_config.json`, and a chat template (external
`chat_template.jinja` or inline in the config). The bridge and its `.build.json`
sidecar must be built from this phlegm revision and a compatible OpenFlowLM
checkout. The CLI validates the sidecar before using the NPU.

The [Phlegm Bench protocol](specs/bench/spec.md) measures prefill and decode at
512, 1024, 2048, and 4096 input tokens, with JSON reports restricted to clean,
optimized builds from matching release tags. Machine metadata collection and
report validation work now (`phlegm bench --help`). A [temporary C++ reference
adapter](benchmarks/reference/README.md) runs the suite against an external
OpenFlowLM checkout, explicitly labeling its results as reference-engine runs.

The native Rust XRT bindings build with the `npu` feature. On Windows, first
create the XRT import library:

```sh
phlegm-core/xrt-shim/build_import_lib.cmd
cargo build --features phlegm-cli/npu
```

On Linux, set `XILINX_XRT` to an XRT install containing `include/xrt` and
`lib/libxrt_coreutil.so`, then build with a C++17 compiler. Set `XRT_INCLUDE_DIR`
or `XRT_LIB_DIR` if those directories are elsewhere. The XRT library directory
must also be on the runtime loader path. This compiles the Rust device bindings;
the model inference path currently still uses the reference bridge.

```sh
export XILINX_XRT=/path/to/xrt
export LD_LIBRARY_PATH="$XILINX_XRT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --features phlegm-cli/npu
```

The tray and the website use pnpm:

```sh
pnpm install
pnpm tray      # phlegm-tray in dev mode
pnpm site      # website on http://localhost:4321/phlegm
```

Kernels build with mlir-aie 1.4.2 + Peano, natively on Windows or in WSL: see
[`open-kernels/open_kernels/README.md`](https://github.com/Cyronius/open-kernels/blob/main/open_kernels/README.md).

The [flow visualization](https://github.com/Cyronius/open-kernels/blob/main/specs/viz/spec.md) models one decode
step from an exported kernel set. The kernel exporter writes `viz.json` automatically when the build
metadata is available. From `open-kernels/`, generate or render it with:

```sh
python -m open_kernels.viz <kernel-set-dir>
python -m open_kernels.viz.page <kernel-set-dir> -o decode.html
python -m pytest specs/viz/tests
```

Open `decode.html` in a browser to play the step and inspect its tiles and streams.

## CI

Pushes and pull requests check changed whitespace, test the Rust core and CLI
without the `npu` feature, and run `pytest.ini`'s offline suite with Python 3.12,
NumPy, ml-dtypes, SciPy and pytest. The checkout includes the `open-kernels`
submodule; its own CI runs the kernel, engine and viz suite. The tray is excluded:
its Tauri build needs a built frontend and Linux GTK/WebKit development packages. Pushed `v*`
tags build the Linux x86_64 CLI and publish it with SHA256SUMS; the C++
bridge and NPU hardware are not covered. Benchmark publication additionally
requires the clean, exact version tag described in [the benchmark spec](specs/bench/spec.md).

## License

MIT — see [`LICENSE`](LICENSE). Third-party parts and FastFlowLM's terms: [`NOTICE.md`](NOTICE.md).
