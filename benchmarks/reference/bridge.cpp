// Temporary process adapter over the externally supplied OpenFlowLM C++ Core.
// No copy of that engine is vendored here. See README.md for build provenance.
#include "open_qwen36/core.hpp"
#include "open_qwen36/vision/prompt.hpp"
#if __has_include("open_qwen36/inkling2_npu.hpp")
#include "open_qwen36/inkling2_npu.hpp"
#define PHLEGM_INKLING2 1
#if __has_include("open_qwen36/inkling2_dspark.hpp")
#include "open_qwen36/inkling2_dspark.hpp"
#define PHLEGM_INKLING2_DSPARK 1
#endif
#if __has_include("open_qwen36/vision/inkling2_vision_npu.hpp")
#include "open_qwen36/vision/inkling2_vision_npu.hpp"
#define PHLEGM_INKLING2_VISION 1
#endif
#endif
#if __has_include("open_qwen36/dflash2.hpp")
#include "open_qwen36/dflash2.hpp"
#define PHLEGM_DFLASH2 1
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using open_qwen36::Core;
using open_qwen36::CoreConfig;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
static void reply(json value) {
    value["ok"] = true;
    std::cout << value.dump() << '\n' << std::flush;
}
static int greedy(const std::vector<float>& logits, size_t n) {
    if (!n || logits.size() < n) throw std::runtime_error("incomplete logits");
    size_t best = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logits; trial discarded");
        if (logits[i] > logits[best]) best = i;
    }
    return static_cast<int>(best);
}
static int greedy(const Core& core) { return greedy(core.logits(), core.real_vocab()); }
static std::vector<int> prompt_ids(const json& request, const Core& core) {
    const auto ids = request.at("prompt").get<std::vector<int>>();
    if (ids.empty() || ids.size() > core.max_ctx()) throw std::runtime_error("prompt must fit the context capacity");
    for (int id : ids) if (id < 0 || static_cast<size_t>(id) >= core.real_vocab())
        throw std::runtime_error("prompt token outside the model vocabulary");
    return ids;
}
// Set by init's "progress": a long prefill then sends {"progress":true} lines, so the client's
// reply timeout measures silence rather than the whole prompt.
static bool g_progress = false;
static constexpr size_t progress_piece = 16384;
static constexpr double progress_every_ms = 20'000;
static Clock::time_point g_last_progress;
static void progress(Core& core) {
    if (!g_progress || elapsed(g_last_progress) < progress_every_ms) return;
    std::cout << json({{"progress", true}, {"position", core.position()}}).dump() << '\n' << std::flush;
    g_last_progress = Clock::now();
}
static void run_prefill(Core& core, const std::vector<int>& ids, const std::string& route, bool want_logits = true) {
    if (static_cast<size_t>(core.position()) + ids.size() > core.max_ctx())
        throw std::runtime_error("prefill exceeds context capacity");
    if (ids.empty()) return;
    g_last_progress = Clock::now();
    if (route == "layer-major" && g_progress && ids.size() > progress_piece) {
        for (size_t at = 0; at < ids.size(); at += progress_piece) {
            const size_t real = std::min(progress_piece, ids.size() - at);
            core.step_gemm_prompt(std::vector<int>(ids.begin() + at, ids.begin() + at + real),
                                  want_logits && at + real == ids.size());
            progress(core);
        }
    } else if (route == "layer-major") {
        core.step_gemm_prompt(ids, want_logits);
    } else if (route == "gemm-block" && !core.mrope_active()) {   // the block-major route has no M-RoPE positions
        const size_t block_size = core.gemm_block_t();
        if (!block_size) throw std::runtime_error("kernel set has no block prefill route");
        for (size_t at = 0; at < ids.size();) {
            const size_t real = std::min(block_size, ids.size() - at);
            std::vector<int> block(ids.begin() + at, ids.begin() + at + real);
            block.resize(block_size, block.back());
            core.step_gemm_block(block, real, want_logits && at + real == ids.size());
            at += real;
            progress(core);
        }
    } else {
        for (size_t i = 0; i < ids.size(); ++i) {
            core.step(ids[i], want_logits && i + 1 == ids.size());
            progress(core);
        }
    }
}

// The bridge receives resized images and temporal groups in prompt order, with RGB8
// bytes after the request line. The vision tower projects each into an M-RoPE token run.
namespace vis = open_qwen36::vision;
struct Vision {
    bool on = false, video = false;
    vis::VitConfig cfg;
    std::string weights;                       // the tower's file, loaded at the first image
    std::unique_ptr<vis::VitWeights> w;
    long long min_pixels = 65536, max_pixels = 1003520;
};
static Vision vision;
static json vision_info(const Core& core, const std::string& model_dir) {
    vision = Vision{};
    if (!core.has_mrope() || core.image_token_id() < 0) return nullptr;
    const auto file = std::filesystem::path(model_dir) / vis::vision_weights_path(model_dir);
    if (!std::filesystem::is_regular_file(file)) return nullptr;
    vision.cfg = file.extension() == ".gguf" ? vis::VitConfig::from_gguf(file.string())
                                           : vis::VitConfig::for_model_dir(model_dir);
    if (vision.cfg.out != static_cast<int>(core.manifest().hidden) || !vision.cfg.deepstack.empty())
        return nullptr;
    vision.weights = file.string();
    vision.on = true;
    vision.video = core.video_token_id() >= 0 && vision.cfg.family == vis::VitFamily::Qwen3VL
                   && vision.cfg.temporal > 0 && vision.cfg.temporal <= 8;
    json info = {{"image_token_id", core.image_token_id()}, {"patch", vision.cfg.patch}, {"merge", vision.cfg.merge},
                 {"min_pixels", vision.min_pixels}, {"max_pixels", vision.max_pixels},
                 {"mean", {0.5, 0.5, 0.5}}, {"std", {0.5, 0.5, 0.5}},
                 {"placeholder", "<|vision_start|><|image_pad|><|vision_end|>"}};
    if (vision.video)
        info["video"] = {{"token_id", core.video_token_id()}, {"temporal", vision.cfg.temporal},
                         {"placeholder", "<|vision_start|><|video_pad|><|vision_end|>"}};
    return info;
}
// RGB8 payload: one still image per entry or the ordered frames of one temporal group.
static std::vector<vis::PromptImage> read_images(const json& request) {
    std::vector<vis::PromptImage> out;
    if (!request.contains("images")) return out;
    if (!vision.on) throw std::runtime_error("this model does not accept images");
    const auto& list = request.at("images");
    if (!list.is_array() || list.empty() || list.size() > 64)
        throw std::runtime_error("invalid image list size");
    const size_t total = request.at("pixels_bytes").get<size_t>();
    struct Payload {
        int width, height, frames;
        size_t frame_bytes;
        bool video;
    };
    std::vector<Payload> payloads;
    size_t want = 0;
    for (const auto& im : list) {
        const int width = im.at("width").get<int>(), height = im.at("height").get<int>();
        const int factor = vision.cfg.patch * vision.cfg.merge;
        const long long px = static_cast<long long>(width) * height;
        if (width <= 0 || height <= 0 || width % factor || height % factor || px > 4 * vision.max_pixels)
            throw std::runtime_error("invalid image dimensions");
        const bool video = im.contains("frames");
        const int count = im.value("frames", 1);
        if (video && (!vision.video || count <= 0 || count > vision.cfg.temporal))
            throw std::runtime_error("invalid video frame group for this model");
        const size_t frame_bytes = static_cast<size_t>(px) * 3;
        payloads.push_back({width, height, count, frame_bytes, video});
        want += frame_bytes * static_cast<size_t>(count);
    }
    if (want != total) throw std::runtime_error("images and pixels_bytes disagree");
    const float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    for (const auto& p : payloads) {
        std::vector<vis::RgbImage> frames;
        for (int i = 0; i < p.frames; ++i) {
            auto& frame = frames.emplace_back();
            frame.width = p.width;
            frame.height = p.height;
            frame.rgb.resize(p.frame_bytes);
            if (!std::cin.read(reinterpret_cast<char*>(frame.rgb.data()), static_cast<std::streamsize>(p.frame_bytes)))
                throw std::runtime_error("short image payload");
        }
        if (p.video) {
            auto groups = vis::patchify_video(vision.cfg, frames, mean, stdv);
            out.push_back(std::move(groups.front()));
        } else {
            out.push_back(vis::patchify(vision.cfg, frames.front(), mean, stdv));
        }
    }
    return out;
}
// Runs of either visual token, each covering one still image or temporal group.
static std::vector<std::pair<size_t, size_t>> image_runs(const Core& core, const std::vector<int>& ids) {
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t i = 0; i < ids.size();) {
        const int token = ids[i];
        if (token != core.image_token_id() && (!vision.video || token != core.video_token_id())) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < ids.size() && ids[j] == token) ++j;
        runs.emplace_back(i, j);
        i = j;
    }
    return runs;
}

static void prefill_with_images(Core& core, const std::vector<int>& ids, const std::vector<vis::PromptImage>& images,
                                const std::string& route, bool want_logits) {
    if (ids.empty()) return;
    if (images.empty()) {
        run_prefill(core, ids, route, want_logits);
        return;
    }
    if (!vision.w) {
        const auto t = Clock::now();
        vision.w = std::make_unique<vis::VitWeights>(vis::load_vit(vision.weights, vision.cfg));
        std::cerr << "bridge: vision tower resident in " << elapsed(t) << " ms\n";
    }
    const auto st = vis::prefill_images(core, vision.cfg, *vision.w, ids, images, route == "layer-major", want_logits);
    std::cerr << "bridge: " << images.size() << " image(s), " << st.image_tokens << " image tokens of " << ids.size()
              << ": vision tower " << st.vit_ms << " ms, prefill " << st.prefill_ms << " ms\n";
}

// Prompt reuse (SERVER-PROMPT-REUSE). Phlegm keeps the bridge's context between requests and
// prefills only what a new prompt adds. The KV rows sit at absolute positions, so moving the
// position back is enough for attention layers; recurrent layers (DeltaNet, short conv) cannot
// be run backwards, so their state is saved at a mark inside a prefill and restored from it.
struct Mark {
    bool valid = false;
    open_qwen36::Snapshot snap;  // the recurrent states and the position; no KV rows
};
static size_t recurrent_layers(const Core& core) {
    size_t n = 0;
    for (int l = 0; l < core.num_layers(); ++l) n += !core.is_attention_layer(l);
    return n;
}
static void set_mark(Core& core, Mark& mark) {
    mark.snap = core.checkpoint();
    for (auto& rows : mark.snap.kv) std::vector<uint8_t>().swap(rows);  // the rows stay in the cache
    mark.valid = true;
}
// Prefill `ids` from the current position, saving the state at the mark asked for: on the block
// routes the last block boundary at or before it (so the split adds no block), else the position
// itself. Returns the mark's position.
static size_t prefill_marked(Core& core, const std::vector<int>& ids, const std::string& route,
                             size_t want, Mark& mark) {
    const size_t pos0 = static_cast<size_t>(core.position());
    if (want < pos0 || want > pos0 + ids.size()) throw std::runtime_error("mark outside the prefill");
    size_t at = want - pos0;
    if (route != "sequential" && core.gemm_block_t()) at -= at % core.gemm_block_t();
    if (at == ids.size()) {
        run_prefill(core, ids, route);
        set_mark(core, mark);
    } else {
        run_prefill(core, std::vector<int>(ids.begin(), ids.begin() + at), route, false);
        set_mark(core, mark);
        run_prefill(core, std::vector<int>(ids.begin() + at, ids.end()), route);
    }
    return pos0 + at;
}
// prefill_marked with images: the mark never splits an image's run (it moves to the run's start), and each part
// takes the images whose runs it holds.
static size_t prefill_marked_images(Core& core, const std::vector<int>& ids, const std::vector<vis::PromptImage>& images,
                                    const std::string& route, size_t want, Mark& mark) {
    const size_t pos0 = static_cast<size_t>(core.position());
    if (want < pos0 || want > pos0 + ids.size()) throw std::runtime_error("mark outside the prefill");
    const size_t want_at = want - pos0;
    size_t at = want_at;
    if (route != "sequential" && core.gemm_block_t()) at -= at % core.gemm_block_t();
    const auto runs = image_runs(core, ids);
    if (runs.size() != images.size()) throw std::runtime_error("the prompt's image runs and the images disagree");
    size_t before = 0;
    for (const auto& [a, b] : runs) {
        if (a < at && at < b) at = b <= want_at ? b : a;   // past the image when the mark allows, else before it
        if (b <= at) ++before;
    }
    const std::vector<vis::PromptImage> head(images.begin(), images.begin() + before), tail(images.begin() + before, images.end());
    if (at == ids.size()) {
        prefill_with_images(core, ids, images, route, true);
        set_mark(core, mark);
    } else {
        prefill_with_images(core, std::vector<int>(ids.begin(), ids.begin() + at), head, route, false);
        set_mark(core, mark);
        prefill_with_images(core, std::vector<int>(ids.begin() + at, ids.end()), tail, route, true);
    }
    return pos0 + at;
}
static int prefill(Core& core, const std::vector<int>& ids, const std::string& route) {
    run_prefill(core, ids, route);
    return greedy(core);
}
// Protocol 2 (SERVER-SPECULATIVE): rows run as decode steps, so they are decode's logits; seeking back discards the rest.
constexpr size_t kVerifyWidth = 16;
struct Pending {
    bool active = false;
    size_t start = 0;
    size_t rows = 0;
    bool verify = false;   // the rows came from Core::step_verify: accepting commits a state slot
    std::vector<int> inputs;
};
// OPEN-SPEC-MTP-QWEN36MOE: the engine's MTP layer drafts from h, the main model's output for the row that produced
// the next input; each accepted row writes its MTP cache row, so the cache stays current.
struct Mtp {
    bool have_h = false;
    bool rows = false;     // row0/row1 hold the pending pass's hidden rows
    std::vector<float> h, row0, row1;
};
static Mtp mtp;
// QWEN36_BRIDGE_STATS=1: one stderr line per request with the speculation cycles and their costs
struct SpecStats {
    int passes = 0, accepted = 0, plain = 0;
    double draft_ms = 0, pass_ms = 0, commit_ms = 0, plain_ms = 0;
    void flush() {
        static const bool on = [] { const char* e = std::getenv("QWEN36_BRIDGE_STATS"); return e && std::string(e) == "1"; }();
        if (on && (passes || plain))
            std::cerr << "bridge stats: passes " << passes << " (both rows " << accepted << "), plain " << plain
                      << "; ms draft " << draft_ms << ", pass " << pass_ms << ", commit " << commit_ms
                      << ", plain " << plain_ms << '\n';
        *this = {};
    }
};
static SpecStats stats;
static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
static void mtp_after_step(Core& core) {
    if (!core.mtp_ready()) return;
    mtp.h = core.hidden_row(false, 0);
    mtp.have_h = true;
}
// A recurrent model verifies through the engine's verify pass (OPEN-VERIFY-ROWS-QWEN36MOE), whose width is fixed.
static size_t verify_width(const Core& core) { return recurrent_layers(core) ? core.verify_rows() : kVerifyWidth; }
// The tokens the engine has run, position by position; the DFlash 2 drafter reads its context from them.
struct Fed {
    std::vector<int> ids;
    void run(const std::vector<int>& more) { ids.insert(ids.end(), more.begin(), more.end()); }
};
static void accept_rows(Core& core, Pending& pending, size_t n, Fed& fed) {
    if (!pending.active) throw std::runtime_error("accept without a pending verify pass");
    if (n > pending.rows) throw std::runtime_error("accept past the pending rows");
    fed.run(std::vector<int>(pending.inputs.begin(), pending.inputs.begin() + n));
    pending.active = false;
    if (pending.verify) {
        const auto t = std::chrono::steady_clock::now();
        if (n) core.verify_commit(n);              // n == 0: the committed state was never touched
        if (core.mtp_ready() && mtp.rows && n) {
            // row n - 1 gave the next input; with two rows, row 0's MTP cache row is written now
            if (n == 2) core.mtp_step(pending.inputs[1], mtp.row0.data(), static_cast<int>(pending.start), false);
            mtp.h = n == 2 ? mtp.row1 : mtp.row0;
            mtp.have_h = true;
        }
        stats.accepted += n == 2;
        stats.commit_ms += ms_since(t);
        return;
    }
    const size_t pos = pending.start + n;
    if (pos != static_cast<size_t>(core.position()) && recurrent_layers(core))
        throw std::runtime_error("a recurrent model's plain step cannot be taken back");
    if (pos != static_cast<size_t>(core.position())) core.seek(static_cast<int>(pos));
}

// Logits follow their reply line as raw binary32 bytes ("logits_f32_le_bytes" of them, little
// endian: the bridge builds only for x86-64), not as 1.3 MB of text inside the JSON.
static void reply_logits(json value, const std::vector<float>& logits, size_t n) {
    if (!n || logits.size() < n) throw std::runtime_error("incomplete logits");
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logits");
    static_assert(sizeof(float) == 4, "logit transport requires binary32");
    const unsigned one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) throw std::runtime_error("logit transport requires little endian");
    value["ok"] = true;
    value["logits_f32_le_bytes"] = n * sizeof(float);
    std::cout << value.dump() << '\n';
    std::cout.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(n * sizeof(float)));
    std::cout.flush();
}
static void reply_logits(json value, const Core& core) {
    reply_logits(std::move(value), core.logits(), core.real_vocab());
}

template <typename Prefill, typename Decode>
static void trial(const json& request, const std::vector<int>& ids, bool survey, size_t capacity,
                  size_t vocab, Prefill prefill, Decode decode) {
    const auto forced = survey ? request.at("decode_tokens").get<std::vector<int>>() : std::vector<int>{};
    for (int token : forced)
        if (token < 0 || static_cast<size_t>(token) >= vocab)
            throw std::runtime_error("survey decode token outside the model vocabulary");
    const size_t outputs = survey ? forced.size() + 1 : request.at("output_tokens").get<size_t>();
    if (outputs < 2 || outputs > 4096 || ids.size() + outputs - 1 > capacity)
        throw std::runtime_error("invalid output length or insufficient context capacity");
    std::vector<double> latencies;
    latencies.reserve(outputs - 1);
    std::vector<int> greedy_tokens;
    if (survey) greedy_tokens.reserve(outputs);
    const auto start = Clock::now();
    int previous = prefill();
    const double prefill_ms = elapsed(start);
    if (survey) greedy_tokens.push_back(previous);
    const auto decode_start = Clock::now();
    for (size_t step = 1; step < outputs; ++step) {
        const auto token_start = Clock::now();
        previous = decode(survey ? forced[step - 1] : previous);
        latencies.push_back(elapsed(token_start));
        if (survey) greedy_tokens.push_back(previous);
    }
    const double decode_ms = elapsed(decode_start);
    json result = {{"prompt_tokens", ids.size()}, {"output_tokens", outputs}, {"decode_steps", latencies.size()},
        {"sample", {{"prefill_ms", prefill_ms}, {"decode_ms", decode_ms}, {"decode_token_ms", latencies}}}};
    if (survey) {
        result["survey_protocol"] = "phlegm-engine-survey-v1";
        result["greedy_tokens"] = greedy_tokens;
    }
    reply(std::move(result));
}

#ifdef PHLEGM_INKLING2
class Inkling2Session {
public:
    Inkling2Session(const CoreConfig& config, const std::string& route, const json& manifest)
        : capacity_(config.max_ctx), chunk_(block_size(route, config.prefill_mode)),
          model_((std::filesystem::path(config.model_dir) / "model.gguf").string(), capacity_,
                 open_qwen36::make_inkling2_npu_experts(config.kernel_dir, config.timeout_ms)) {
#ifdef PHLEGM_INKLING2_VISION
        const auto mmproj = std::filesystem::path(config.model_dir) / "mmproj.gguf";
        const auto abi = manifest.value("abi", std::string{});
        if ((abi == "inkling2-routed-v9" || abi == "inkling2-routed-v10" || abi == "inkling2-routed-v11") &&
            std::filesystem::is_regular_file(mmproj)) {
            mmproj_ = mmproj.string();
            kernel_dir_ = config.kernel_dir;
            timeout_ms_ = config.timeout_ms;
        }
#endif
#ifdef PHLEGM_INKLING2_DSPARK
        const auto draft = std::filesystem::path(config.model_dir) / "dspark.gguf";
        if (can_verify() && std::filesystem::is_regular_file(draft)) draft_path_ = draft.string();
#endif
    }

    void ready(const std::string& device) const {
        json info = {{"device", device}, {"context_capacity", capacity_}, {"real_vocab", vocab},
                     {"layers", open_qwen36::Inkling2Host::layer_count}, {"weights_file", "model.gguf"},
                     {"prefill_chunk", chunk_}, {"prefill_route", chunk_ == 1 ? "sequential" : "layer-major"},
                     {"prefill_device", chunk_ == 1 || model_.block_experts_available() ? "mixed" : "host"}};
#ifdef PHLEGM_INKLING2_VISION
        if (!mmproj_.empty()) info["image_placeholder"] = 200054;
#endif
        if (can_verify()) info["verify_width"] = draft_path_.empty() ? lookup_width : draft_width;
        if (!draft_path_.empty()) info["draft"] = {{"method", "dspark"}, {"max", draft_width - 1}};
        // Below 16 rows a block-route pass costs more than the decode tokens it can save.
        if (can_verify() && draft_path_.empty()) info["long_verify"] = {{"max_rows", wide_width}, {"min_rows", 16}};
        reply(std::move(info));
    }

    void request(const std::string& command, const json& req) {
        if (command == "reset") {
            reset(req.value("dspark", false));
            reply({});
#ifdef PHLEGM_INKLING2_VISION
        } else if (command == "encode_image") {
            encode_image(req);
        } else if (command == "prefill_image_chunk") {
            prefill_image(req);
#endif
        } else if (command == "verify_logits") {
            if (!can_verify() || req.value("accept", 0) != 0)
                throw std::runtime_error("unsupported Inkling 2 verify request");
            auto tokens = req.at("tokens").get<std::vector<int>>();
            const auto draft_count = req.value("draft", size_t{0});
            if (tokens.empty() || tokens.size() > (capture() ? draft_width : wide_width))
                throw std::runtime_error("invalid verify width");
            if (draft_count) {
#ifdef PHLEGM_INKLING2_DSPARK
                if (!draft_ || tokens.size() != 1 || draft_->position() != model_.position())
                    throw std::runtime_error("DSpark requires an aligned prefix and one anchor");
                const auto proposals = draft_->propose(tokens.front(), draft_count);
                tokens.insert(tokens.end(), proposals.begin(), proposals.end());
#else
                throw std::runtime_error("this bridge was built without DSpark");
#endif
            }
            const auto logits = model_.verify(tokens, capture());
            reply_logits({{"position", model_.position()}, {"rows", tokens.size()}, {"tokens", tokens}},
                         logits, tokens.size() * vocab);
        } else if (command == "accept") {
            const auto accepted = req.at("n").get<size_t>();
            model_.accept(accepted);
            append_draft(accepted);
            reply({{"position", model_.position()}});
        } else if (command == "prefill_chunk") {
            const auto ids = req.at("prompt").get<std::vector<int>>();
            if (ids.empty() || ids.size() > chunk_) throw std::runtime_error("invalid Inkling 2 prefill chunk");
            append(ids, false);
            reply({{"position", model_.position()}});
        } else if (command == "prefill" || command == "prefill_logits") {
            respond(prefill(req.at("prompt").get<std::vector<int>>()), command == "prefill_logits");
        } else if (command == "decode" || command == "decode_logits") {
            respond(append({req.at("token").get<int>()}, true), command == "decode_logits");
        } else if (command == "trial" || command == "survey_trial") {
            const auto ids = req.at("prompt").get<std::vector<int>>();
            reset(false);
            trial(req, ids, command == "survey_trial", capacity_, vocab,
                  [&] { return greedy(prefill(ids), vocab); },
                  [&](int token) { return greedy(model_.append({token}), vocab); });
        } else {
            throw std::runtime_error("unsupported Inkling 2 command");
        }
    }

private:
    static constexpr size_t vocab = open_qwen36::Inkling2Host::vocabulary_size;
    static constexpr size_t lookup_width = 4;
    static constexpr size_t draft_width = open_qwen36::Inkling2Host::verify_limit;
    static constexpr size_t wide_width = open_qwen36::Inkling2Host::wide_verify_limit;
    static_assert(lookup_width <= draft_width);
    size_t capacity_, chunk_;
    open_qwen36::Inkling2Host model_;
    std::string draft_path_;
#ifdef PHLEGM_INKLING2_DSPARK
    std::unique_ptr<open_qwen36::Inkling2Dspark> draft_;
    std::vector<float> draft_features_;
#endif
#ifdef PHLEGM_INKLING2_VISION
    std::string mmproj_, kernel_dir_;
    unsigned timeout_ms_ = 0;
    std::unique_ptr<open_qwen36::vision::Inkling2Vision> vision_;
    std::vector<float> image_;
    size_t image_at_ = 0;
    static constexpr size_t image_width = open_qwen36::Inkling2Host::embedding_width;

    void encode_image(const json& req) {
        if (mmproj_.empty()) throw std::runtime_error("vision requires an Inkling 2 vision bundle and mmproj.gguf");
        if (!image_.empty()) throw std::runtime_error("previous image prefill is incomplete");
        const int width = req.at("width").get<int>(), height = req.at("height").get<int>();
        if (width < 40 || width > 4096 || height < 40 || height > 4096)
            throw std::runtime_error("image sides must be 40–4096 pixels");
        const size_t rows = static_cast<size_t>((width + 39) / 40) * ((height + 39) / 40);
        if (rows > capacity_ - model_.position()) throw std::runtime_error("image exceeds context capacity");
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
        if (!std::cin.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size())))
            throw std::runtime_error("incomplete RGB input");
        if (!vision_) {
            auto backend = open_qwen36::vision::make_inkling2_vision_npu(kernel_dir_, timeout_ms_);
            if (!backend) throw std::runtime_error("missing Inkling 2 vision backend");
            vision_ = std::make_unique<open_qwen36::vision::Inkling2Vision>(mmproj_, std::move(backend));
        }
        image_ = vision_->encode(rgb, width, height);
        if (image_.size() != rows * image_width) throw std::runtime_error("image encoder returned unexpected rows");
        image_at_ = 0;
        reply({{"image_rows", rows}});
    }

    void prefill_image(const json& req) {
        const auto rows = req.at("rows").get<size_t>();
        const size_t remain = (image_.size() - image_at_) / image_width;
        if (!rows || rows > chunk_ || rows > remain) throw std::runtime_error("invalid image prefill block");
        const bool want = req.value("want_logits", false);
        const size_t end = image_at_ + rows * image_width;
        std::vector<float> block(image_.begin() + image_at_, image_.begin() + end);
        const auto logits = model_.append_embeddings(std::move(block), want, {}, capture());
        append_draft(rows);
        image_at_ = end;
        if (image_at_ == image_.size()) {
            image_.clear();
            image_at_ = 0;
        }
        json ack = {{"position", model_.position()}};
        if (want) reply_logits(std::move(ack), logits, vocab);
        else reply(std::move(ack));
    }
#endif

    bool can_verify() const { return chunk_ >= lookup_width && model_.block_experts_available(); }

    void reset(bool prepare_draft) {
        if (prepare_draft && draft_path_.empty()) throw std::runtime_error("DSpark requires dspark.gguf and block verify");
#ifdef PHLEGM_INKLING2_DSPARK
        if (!prepare_draft) draft_.reset();
        else if (draft_) draft_->reset();
        else draft_ = std::make_unique<open_qwen36::Inkling2Dspark>(draft_path_, model_.weights(), capacity_);
        draft_features_.clear();
#endif
        model_.reset();
#ifdef PHLEGM_INKLING2_VISION
        image_.clear();
        image_at_ = 0;
#endif
    }

    std::vector<float>* capture() {
#ifdef PHLEGM_INKLING2_DSPARK
        if (draft_) return &draft_features_;
#endif
        return nullptr;
    }

    void append_draft(size_t count) {
#ifdef PHLEGM_INKLING2_DSPARK
        if (draft_) {
            draft_->append(draft_features_, count);
            draft_features_.clear();
        }
#else
        (void)count;
#endif
    }

    std::vector<float> append(const std::vector<int>& ids, bool want_logits) {
        auto logits = model_.append(ids, want_logits, {}, capture());
        append_draft(ids.size());
        return logits;
    }

    static size_t block_size(const std::string& route, const std::string& mode) {
        if (mode != "lean" && mode != "fast") throw std::runtime_error("unsupported Inkling 2 prefill mode");
        if (route == "sequential") return 1;
        if (route != "auto" && route != "block") throw std::runtime_error("unsupported Inkling 2 prefill route");
        if (mode == "lean") return 64;
        // A chunk of several 256-row attention blocks: the engine attends it a block at a time and runs the experts
        // and the dense projections over the whole chunk (1.4x the 256-token chunks at 8K, the same logits within
        // prefill's rounding). 4,096 tokens give an expert 256 rows a visit on average, which fills the 96-row slots
        // of its weight passes: 149 tok/s against 140 with 2,048 at 8K (2026-11-28).
        // Test-only: INKLING2_TEST_PREFILL_CHUNK sets another multiple of 256.
        if (const char* text = std::getenv("INKLING2_TEST_PREFILL_CHUNK")) {
            const size_t rows = std::strtoull(text, nullptr, 10);
            if (!rows || rows % 256) throw std::runtime_error("INKLING2_TEST_PREFILL_CHUNK must be a multiple of 256");
            return rows;
        }
        return 4096;
    }

    std::vector<float> prefill(const std::vector<int>& ids) {
        if (ids.empty() || ids.size() > capacity_ - model_.position())
            throw std::runtime_error("prompt must fit the context capacity");
        std::vector<float> logits;
        for (size_t at = 0; at < ids.size();) {
            const size_t end = std::min(at + chunk_, ids.size());
            logits = append(std::vector<int>(ids.begin() + at, ids.begin() + end), end == ids.size());
            at = end;
        }
        return logits;
    }

    static void respond(const std::vector<float>& logits, bool want_logits) {
        if (want_logits) reply_logits({}, logits, vocab);
        else reply({{"token", greedy(logits, vocab)}});
    }
};
#endif
#ifdef PHLEGM_DFLASH2
using Drafter = open_qwen36::dflash2::Proposer;
#else
struct Drafter {};
#endif
static bool qwen35_kernels(const std::string& dir) {
    std::ifstream in(std::filesystem::path(dir) / "manifest.json");
    if (!in) return false;
    try { return json::parse(in).value("family", "") == "qwen35"; } catch (...) { return false; }
}
static void send_rows(const std::vector<int>& tokens, size_t start, const std::vector<float>& rows) {
    json value = {{"ok", true}, {"rows", tokens.size()}, {"tokens", tokens}, {"position", start},
                  {"logits_f32_le_bytes", rows.size() * sizeof(float)}};
    std::cout << value.dump() << '\n';
    std::cout.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    std::cout.flush();
}
// A model with recurrent layers verifies in the engine's fixed-width pass (OPEN-VERIFY-ROWS-QWEN36MOE): rows past
// the drafts repeat the last token and are never committed. One row runs as a plain step, which is cheaper.
static void verify_pass(Core& core, Pending& pending, const json& request, Drafter* drafter, const Fed& fed) {
    auto tokens = request.at("tokens").get<std::vector<int>>();
    const size_t width = core.verify_rows(), n = core.real_vocab();
    const size_t draft = request.value("draft", size_t{0});
    if (tokens.empty() || tokens.size() > width) throw std::runtime_error("verify takes 1 to verify_width tokens");
    for (int id : tokens) if (id < 0 || static_cast<size_t>(id) >= n)
        throw std::runtime_error("verify token outside the model vocabulary");
    const size_t start = static_cast<size_t>(core.position());
    mtp.rows = mtp.have_h = false;
    if (draft) {
        if (!drafter || tokens.size() != 1) throw std::runtime_error("drafts need the DFlash 2 drafter and one anchor");
#ifdef PHLEGM_DFLASH2
        // a context the bridge cannot name (a trial ran) drafts nothing rather than from the wrong tokens
        if (fed.ids.size() == start) {
            const auto more = drafter->propose(fed.ids, tokens.front(), std::min(draft, width - 1));
            tokens.insert(tokens.end(), more.begin(), more.end());
        }
#endif
    }
    // the narrowest pass that holds the rows; its padding rows repeat the last token
    auto pass_rows = [&](size_t want) {
        for (size_t w : core.verify_widths()) if (w >= want) return w;
        return width;
    };
    // the pass writes all its rows' KV: near the end of the context drop the bridge's own drafts
    if (tokens.size() > 1 && start + pass_rows(tokens.size()) > core.max_ctx() && draft) tokens.resize(1);
    const size_t pw = pass_rows(tokens.size());
    if (start + (tokens.size() > 1 ? pw : 1) > core.max_ctx()) throw std::runtime_error("verify exceeds context capacity");
    std::vector<float> rows(tokens.size() * n);
    bool pass = tokens.size() > 1;
    if (pass) {
        std::vector<int> padded(tokens);
        padded.resize(pw, tokens.back());
        std::vector<int> argmax(pw);
        core.step_verify(padded.data(), argmax.data(), true, pw);
        for (size_t r = 0; r < tokens.size(); ++r) std::copy(core.verify_logits(r), core.verify_logits(r) + n, rows.begin() + r * n);
    } else {
        core.step(tokens.front(), true);
        if (core.logits().size() < n) throw std::runtime_error("incomplete logits");
        std::copy(core.logits().begin(), core.logits().begin() + n, rows.begin());
    }
    for (float v : rows) if (!std::isfinite(v)) throw std::runtime_error("nonfinite logits");
    pending = {true, start, tokens.size(), pass, tokens};
    send_rows(tokens, start, rows);
}
static void verify(Core& core, Pending& pending, const json& request) {
    auto tokens = request.at("tokens").get<std::vector<int>>();
    const int ndraft = request.value("draft", 0);
    if (ndraft) {
        if (!core.mtp_ready() || ndraft != 1 || tokens.size() != 1 || verify_width(core) != 2)
            throw std::runtime_error("this bridge drafts one MTP token after one input (OFLM_OPEN_MTP=1)");
        if (!mtp.have_h) throw std::runtime_error("an MTP draft needs a prefill or decode first");
        if (tokens[0] < 0 || static_cast<size_t>(tokens[0]) >= core.real_vocab())
            throw std::runtime_error("verify token outside the model vocabulary");
        const auto t = std::chrono::steady_clock::now();
        tokens.push_back(core.mtp_step(tokens[0], mtp.h.data(), core.position() - 1, true));
        stats.draft_ms += ms_since(t);
    }
    const size_t width = verify_width(core);
    if (!width) throw std::runtime_error("verify needs a model without recurrent layers, or the engine's verify pass (OFLM_OPEN_VERIFY=1)");
    if (tokens.empty() || tokens.size() > width)
        throw std::runtime_error("verify takes 1 to " + std::to_string(width) + " tokens");
    for (int id : tokens) if (id < 0 || static_cast<size_t>(id) >= core.real_vocab())
        throw std::runtime_error("verify token outside the model vocabulary");
    const size_t start = static_cast<size_t>(core.position()), n = core.real_vocab();
    if (start + tokens.size() > core.max_ctx()) throw std::runtime_error("verify exceeds context capacity");
    std::vector<float> rows(tokens.size() * n);
    // one input on a recurrent model is a plain step: the verify pass would cost two rows for it
    const bool recurrent = recurrent_layers(core) > 0, pass = recurrent && tokens.size() > 1;
    const auto t0 = std::chrono::steady_clock::now();
    if (recurrent && !pass && core.mtp_ready() && mtp.have_h)
        core.mtp_step(tokens[0], mtp.h.data(), static_cast<int>(start) - 1, false);   // keeps the MTP cache current
    if (pass) {
        // a short request fills the pass's rows with its last token; those rows are never accepted
        std::vector<int> ids(width, tokens.back()), am(width);
        std::copy(tokens.begin(), tokens.end(), ids.begin());
        core.step_verify(ids.data(), am.data(), true);
        if (core.mtp_ready()) {
            mtp.row0 = core.hidden_row(true, 0);
            mtp.rows = true;
            mtp.row1 = core.hidden_row(true, 1);
        }
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!pass) {
            core.step(tokens[i], true);
            if (recurrent) mtp_after_step(core);
        }
        const float* lp = pass ? core.verify_logits(i) : core.logits().data();
        const std::vector<float> logits(lp, lp + n);
        if (logits.size() < n) throw std::runtime_error("incomplete logits");
        for (size_t v = 0; v < n; ++v)
            if (!std::isfinite(logits[v])) throw std::runtime_error("nonfinite logits");
        std::copy(logits.begin(), logits.begin() + n, rows.begin() + i * n);
    }
    (pass ? stats.pass_ms : stats.plain_ms) += ms_since(t0);
    ++(pass ? stats.passes : stats.plain);
    pending = {true, start, tokens.size(), pass, tokens};
    send_rows(tokens, start, rows);
}

int main() {
    // Rust owns this process and its device lock. Exit without XRT destruction:
    // after a dispatch failure, unwinding through driver objects can hang/crash.
    // The OS releases all process-owned device resources on exit.
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<Core> core;
#ifdef PHLEGM_INKLING2
    std::unique_ptr<Inkling2Session> inkling2;
    constexpr size_t inkling_request_limit = 8'000'000;
#endif
    std::string route;
    Mark mark;
    Pending pending;
    Fed fed;
    std::unique_ptr<Drafter> drafter;
    bool qwen35 = false;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);    // image requests can carry RGB bytes
    _setmode(_fileno(stdout), _O_BINARY);  // the logits are raw bytes
    _setmode(_fileno(stdin), _O_BINARY);   // so are the images' pixels
#endif
    reply({{"protocol", 2}, {"engine", "openflowlm-cpp-reference"}});
    try {
        std::string line;
        while (std::getline(std::cin, line)) {
            // a prompt line: up to about 8 bytes a token id, so 16 MB holds a 2M-token context
            size_t request_limit = 16'000'000;
#ifdef PHLEGM_INKLING2
            if (inkling2) request_limit = std::max(request_limit, inkling_request_limit);
#endif
            if (line.size() > request_limit) throw std::runtime_error("request exceeds the bridge limit");
            const json request = json::parse(line);
            const std::string command = request.at("command").get<std::string>();
            static const bool trace = [] { const char* e = std::getenv("QWEN36_BRIDGE_TRACE"); return e && *e; }();
            if (trace) {
                json t = request;
                if (t.contains("prompt")) t["prompt"] = t["prompt"].size();
                std::cerr << "bridge <- " << t.dump() << " at " << (core ? core->position() : -1) << std::endl;
            }
            if (command == "quit") { stats.flush(); reply({}); std::_Exit(0); }
            if (command == "reset" || command == "rewind" || command == "prefill_logits") stats.flush();
            if (command == "init") {
                if (device) throw std::runtime_error("engine already loaded");
                CoreConfig config;
                config.model_dir = request.at("model_dir").get<std::string>();
                config.kernel_dir = request.at("kernel_dir").get<std::string>();
                config.max_ctx = request.at("max_ctx").get<size_t>();
                config.timeout_ms = request.at("dispatch_timeout_ms").get<unsigned>();
                config.prefill_mode = request.at("prefill_mode").get<std::string>();
                config.verbose = false;
                // an older phlegm sends no mode: load whatever the kernels and GGUF allow
                const std::string spec = request.value("speculative", std::string("auto"));
                if (spec != "off" && spec != "lookup" && spec != "mtp" && spec != "auto" && spec != "dflash2")
                    throw std::runtime_error("unknown speculative mode " + spec);
                config.verify = spec != "off";
                config.mtp = spec == "mtp" || spec == "auto";
                g_progress = request.value("progress", false);
                const auto wanted = request.at("prefill_route").get<std::string>();
#ifdef PHLEGM_INKLING2
                std::ifstream kernel_manifest(std::filesystem::path(config.kernel_dir) / "manifest.json");
                if (!kernel_manifest) throw std::runtime_error("missing kernel manifest.json");
                const auto manifest = json::parse(kernel_manifest);
                if (manifest.value("family", std::string{}) == "inkling2") {
                    if (config.max_ctx < 2 || config.max_ctx > open_qwen36::Inkling2Host::max_context || !config.timeout_ms)
                        throw std::runtime_error("invalid Inkling 2 context capacity or dispatch timeout");
                    device = std::make_unique<xrt::device>(0u);
                    inkling2 = std::make_unique<Inkling2Session>(config, wanted, manifest);
                    inkling2->ready(device->get_info<xrt::info::device::name>());
                    continue;
                }
#endif
                // no upper cap: models reach 1M tokens, and the engine's allocations fail on a context too large
                if (config.max_ctx < 2 || !config.timeout_ms)
                    throw std::runtime_error("invalid context capacity or dispatch timeout");
                if (!std::filesystem::is_regular_file(std::filesystem::path(config.kernel_dir) / "manifest.json"))
                    throw std::runtime_error("missing kernel manifest.json");
                const auto md = std::filesystem::path(config.model_dir);
                if (!std::filesystem::is_regular_file(md / "model.gguf") && !std::filesystem::is_regular_file(md / "model.q4nx"))
                    throw std::runtime_error("reference model directory needs model.gguf or model.q4nx");
                // Model-dir convention: dflash2/drafter.gguf and dflash2/kernels/ turn on the DFlash 2 drafter,
                // which needs the kernel set's verify pass (loaded only on request: it costs hardware contexts).
                const auto draft_dir = md / "dflash2";
                const bool want_draft = std::filesystem::is_regular_file(draft_dir / "drafter.gguf") &&
                    std::filesystem::is_regular_file(draft_dir / "kernels/manifest.json") &&
                    std::filesystem::is_regular_file(md / "model.gguf");
                // dense Qwen3.5 kernel sets may carry a verify pass; it lets lookup speculate on a recurrent model
                qwen35 = qwen35_kernels(config.kernel_dir);
                device = std::make_unique<xrt::device>(0u);
                core = std::make_unique<Core>(config, device.get());
                core->set_decode_route("npu");
                core->load_weights();
#ifdef PHLEGM_DFLASH2
                if (want_draft && (spec == "auto" || spec == "dflash2") && core->verify_rows() >= 2)
                    drafter = std::make_unique<Drafter>(*core, (draft_dir / "drafter.gguf").string(),
                                                        (draft_dir / "kernels").string(), (md / "model.gguf").string(), false);
#else
                (void)want_draft;
#endif
                if (wanted == "sequential") route = "sequential";
                else if (wanted == "auto") route = core->layer_major_ok() ? "layer-major" : (core->gemm_block_t() ? "gemm-block" : "sequential");
                else if (wanted == "block" && core->gemm_block_t()) route = "gemm-block";
                else throw std::runtime_error("unsupported requested prefill route");
                json hello{{"device", device->get_info<xrt::info::device::name>()},
                    {"context_capacity", core->max_ctx()}, {"layers", core->num_layers()},
                    {"real_vocab", core->real_vocab()}, {"prefill_route", route},
                    {"weights_file", core->is_gguf() ? "model.gguf" : "model.q4nx"},
                    {"recurrent_layers", recurrent_layers(*core)},
                    {"verify_width", verify_width(*core)}, {"verify_ref", true},
                    {"draft", drafter ? json{{"method", "dflash2"}, {"max", core->verify_rows() - 1}}
                        : core->mtp_ready() && verify_width(*core) == 2 ? json{{"method", "mtp"}, {"max", 1}} : json(nullptr)},
                    {"vision", vision_info(*core, config.model_dir)}};
                // A fixed-width recurrent pass costs the same for any draft length: with 3 or more rows, lookup drafts
                // only whole matches and needs min_rows - 1 of them (PHLEGM_VERIFY_MIN_ROWS overrides the 3).
                // With passes of several widths a short draft runs a narrow pass, so lookup drafts every match.
                const auto widths = core->verify_widths();
                if (qwen35 && !drafter && recurrent_layers(*core) && widths.size() > 1) {
                    hello["verify_widths"] = widths;
                } else if (qwen35 && !drafter && recurrent_layers(*core) && core->verify_rows() >= 3) {
                    const char* m = std::getenv("PHLEGM_VERIFY_MIN_ROWS");
                    const size_t min_rows = m ? std::strtoul(m, nullptr, 10) : 3;
                    hello["long_verify"] = {{"min_rows", min_rows}, {"max_rows", core->verify_rows()}};
                }
                reply(hello);
                continue;
            }
#ifdef PHLEGM_INKLING2
            if (inkling2) { inkling2->request(command, request); continue; }
#endif
            if (!core) throw std::runtime_error("init is required before inference");
            if (command == "verify_logits") {
                if (pending.active) accept_rows(*core, pending, request.at("accept").get<size_t>(), fed);
                else if (request.at("accept").get<size_t>() != 0) throw std::runtime_error("accept without a pending verify pass");
                // Qwen3.5 lookup and DFlash 2 use the variable-width pass; Qwen3.6 MTP and the rest keep verify()
                if (drafter || (qwen35 && recurrent_layers(*core))) verify_pass(*core, pending, request, drafter.get(), fed);
                else verify(*core, pending, request);
                continue;
            }
            if (command == "accept") {
                accept_rows(*core, pending, request.at("n").get<size_t>(), fed);
                reply({{"position", core->position()}});
                continue;
            }
            if (pending.active) throw std::runtime_error("a verify pass is pending; accept it first");
            if (command == "reset") { core->reset(); mark.valid = false; mtp.have_h = false; fed.ids.clear(); reply({}); }
            else if (command == "rewind") {
                mtp.have_h = false;
                // Back to `pos` <= the position: the mark's own position (its states restored), or
                // anywhere on a model without recurrent layers. Rows past `pos` are rewritten later.
                const size_t pos = request.at("pos").get<size_t>();
                if (pos > static_cast<size_t>(core->position())) throw std::runtime_error("rewind past the position");
                if (mark.valid && pos == static_cast<size_t>(mark.snap.pos)) core->restore(mark.snap);
                else if (recurrent_layers(*core)) throw std::runtime_error("rewind to a position without a mark");
                else if (pos == 0) core->reset();
                else core->seek(static_cast<int>(pos));
                if (mark.valid && pos < static_cast<size_t>(mark.snap.pos)) mark.valid = false;
                if (fed.ids.size() >= pos) fed.ids.resize(pos);
                reply({{"position", core->position()}});
            } else if (command == "prefill") {
                const auto ids = prompt_ids(request, *core);
                fed.run(ids);
                const int tok = prefill(*core, ids, route);
                mtp_after_step(*core);
                reply({{"token", tok}});
            } else if (command == "decode") {
                const int token = request.at("token").get<int>();
                if (token < 0 || static_cast<size_t>(token) >= core->real_vocab()) throw std::runtime_error("invalid decode token");
                core->step(token, true);
                mtp_after_step(*core);
                fed.run({token});
                reply({{"token", greedy(*core)}});
            } else if (command == "prefill_logits") {
                // Continues from the current position (a fresh request resets first). With `mark`,
                // also saves the recurrent state there (prefill_marked) and replies with its position.
                const auto images = read_images(request);
                const auto ids = prompt_ids(request, *core);
                fed.run(ids);
                if (mark.valid && static_cast<size_t>(core->position()) < static_cast<size_t>(mark.snap.pos))
                    mark.valid = false;
                const auto runs = image_runs(*core, ids);
                if (!images.empty() || !runs.empty()) {
                    if (images.size() != runs.size())
                        throw std::runtime_error("the prompt's image runs and the request's images disagree");
                    if (request.contains("mark")) {
                        const size_t at = prefill_marked_images(*core, ids, images, route, request.at("mark").get<size_t>(), mark);
                        mtp_after_step(*core);
                        reply_logits({{"mark", at}}, *core);
                    } else {
                        prefill_with_images(*core, ids, images, route, true);
                        mtp_after_step(*core);
                        reply_logits(json::object(), *core);
                    }
                } else if (request.contains("mark")) {
                    const size_t at = prefill_marked(*core, ids, route, request.at("mark").get<size_t>(), mark);
                    mtp_after_step(*core);
                    reply_logits({{"mark", at}}, *core);
                } else {
                    run_prefill(*core, ids, route);
                    mtp_after_step(*core);
                    reply_logits(json::object(), *core);
                }
            } else if (command == "decode_logits") {
                const int token = request.at("token").get<int>();
                if (token < 0 || static_cast<size_t>(token) >= core->real_vocab()) throw std::runtime_error("invalid decode token");
                core->step(token, true);
                mtp_after_step(*core);
                fed.run({token});
                reply_logits(json::object(), *core);
            } else if (command == "trial" || command == "survey_trial") {
                const auto ids = prompt_ids(request, *core);
                core->reset();                 // excluded; a trial never reuses a prompt
                mark.valid = false;
                fed.ids.assign(1, -1);         // a trial's tokens are not tracked: no drafts until the next reset
                trial(request, ids, command == "survey_trial", core->max_ctx(), core->real_vocab(),
                      [&] { return prefill(*core, ids, route); },
                      [&](int token) { core->step(token, true); return greedy(*core); });
            } else throw std::runtime_error("unknown command");
        }
        std::_Exit(0);
    } catch (const std::exception& e) {
        std::cout << json({{"ok", false}, {"error", e.what()}}).dump() << '\n' << std::flush;
        std::_Exit(1);                         // a failed engine is never reused
    }
}
