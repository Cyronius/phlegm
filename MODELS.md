# Phlegm model support

Phlegm runs models on AMD Ryzen AI XDNA2 NPUs. Phlegm v0.1.3 uses [Open Kernels v0.1.2](https://github.com/Cyronius/open-kernels/releases/tag/v0.1.2). Each model needs compatible local weights and a matching kernel bundle. See the [bridge build and run instructions](benchmarks/reference/README.md) for text models and the [image server instructions](specs/server/spec.md#server-model-switching-one-server-for-chat-images-and-embeddings-u7) for configuring image models.

## Recommended models

Start with these model and weight combinations. The notes describe the routes verified so far.

| Model | Weights and coverage |
| --- | --- |
| Qwen3 0.6B | Unsloth Q4_K_S GGUF. Small text model for quick local runs. |
| Qwen3.5 2B, 4B and 9B | Unsloth Q4_K_S GGUF. Text generation on all three. Prompt lookup is enabled by default on 4B and 9B. |
| Qwen3.6 35B-A3B | Unsloth UD-Q4_K_S GGUF. Text generation, including MTP draft support on the matching bundle. |
| Gemma 4 E2B and E4B | Google QAT Q4_0 GGUF. Text generation with the matching 8-bit global KV cache bundles. |
| Granite 4.2 3B | IBM Q4_1 GGUF. Use a Granite 4.2 3B bundle exported with Open Kernels v0.1.1 or later. |
| gpt-oss 20B | ggml-org MXFP4 GGUF. Keep the publisher's `generation_config.json` alongside the tokenizer so chat can continue from reasoning to the final answer. |
| Inkling 2 Mini | ggml-org IQ4_NL GGUF with Q8_0 tensors. Text generation and long-context validation. |
| Ternary Bonsai 2 and 2.5 27B | PrismML PQ2_0 GGUF. Text generation. Both use the same kernel set and can use the Bonsai 2 DFlash 2 drafter. |
| FLUX.2 [klein] 4B distilled | Q8_0 GGUF transformer with the matching text encoder, VAE and tokenizer. Image generation and single-image editing at 512 and 1024 with matching kernel bundles. |

Model-by-model kernel coverage, benchmarks and known gaps are tracked in the [Open Kernels recommended-models tracker](https://github.com/Cyronius/open-kernels/blob/v0.1.2/RECOMMENDED_MODELS.md).

## Supported models

The inventory below includes the recommended models above. It covers the models documented here and the built-in text registry. Older entries may need the weights and kernel bundles used in their original validation. Many variants share a recipe, so check the exact model and weight format before choosing a bundle.

### Text generation

| Family | Models |
| --- | --- |
| Qwen | Qwen3 0.6B, Qwen3.5 2B, 4B and 9B, and Qwen3.6 35B-A3B |
| Gemma | Gemma 4 E2B, E4B and 26B-A4B Instruct |
| Granite | Granite 4.2 3B |
| OpenAI | gpt-oss 20B |
| Inkling | Inkling 2 Mini |
| PrismML | Ternary Bonsai 2 and 2.5 27B |
| Llama | Llama 3.2 1B |
| Liquid AI | LFM3 1.7B and LFM2.5 24B-A2B |
| NVIDIA | Nemotron 3.5 Lightning 30B-A3B |
| Other text models | Clover 35B-A3B Preview, Flint 40B-A2.5B, Hy-Memory 30B-A3B, KAT Coder V2.5 Dev, MiniCPM5 2B, Nanbeige 4.3 33B, Nex N2.5 Mini, Ornith 1.5 35B-A3B, Underdog Saluki 27B, and Xing 4.0 29B-A4B |

The [built-in registry](phlegm-core/config/model_list.json) lists exact preset tags and variants. Run `phlegm config list` to see those presets.

### Image generation

| Model | Verified path |
| --- | --- |
| FLUX.2 [klein] 4B distilled | Text-to-image and single-reference editing at 512 and 1024. |
| FLUX 3 Image Klein | Text-to-image and single-reference editing with a matching local configuration and prompt bucket. |
| MOSS Image SFT | Text-to-image at 512. |
| Qwen Image 2.1 | Text-to-image at 512. |

Image coverage and limits are recorded in the [native image model notes](PLAN.md#native-image-model-support).

### Embeddings

- **Trit Embed 3L** through `phlegm serve --embed-model` with its packed model, tokenizer and NPU bundle. [Embedding server instructions](specs/server/spec.md#server-embeddings-trit-embeddings)

- **BERT-family embeddings** through `phlegm serve --embed-model` and `phlegm bench embed`. The native NPUE route covers all-MiniLM-L6-v2, BGE small/base/large en-v1.5, Nomic Embed Text v1.5 and GTE Multilingual Base. Use the matching Q8_0 GGUF or prepared NPUE pack and kernel design. The documented native worker build uses an x64 MSVC shell and XRT. [BERT setup and hardware evidence](https://github.com/Cyronius/open-kernels/blob/v0.1.2/specs/open-engine/bert-embeddings-production-bar.md)

### Speech transcription

- **Whisper large-v3-turbo** through `phlegm run`, `phlegm serve` and `phlegm bench transcribe`. Use a compatible GGUF model directory, the matching Open Kernels worker and kernel bundle, and FFmpeg. The HTTP route supports text, JSON, SRT, WebVTT and verbose JSON with optional word timings. [Whisper build and run instructions](https://github.com/Cyronius/open-kernels/blob/v0.1.2/specs/open-engine/whisper-v3-turbo.md#run-serve-and-benchmark)
