// model.h - Inkling-2-Mini on the CPU of a tablet: one conversation, tokens in, logits out.
//
// The computation follows Strata's CPU backend (engine/src/inkling2/ink_cpu_backend.cpp) step by step; what differs is where the
// weights live (mapped file instead of decoded copies), how they are multiplied (kernels.h) and how the work is split.
// MIT License - part of the Strata tablet port.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "expert_cache.h"
#include "token_model.h"

namespace ink2 {
struct InkCfg;
}

namespace ink2::tab {

struct EngineOptions {
    std::string path;             // the .strata file
    int max_context = 8192;       // tokens
    int threads = 0;              // 0 = choose (default_threads())
    int max_threads = 0;          // upper limit for set_threads(); 0 = number of cores
    int io_threads = 4;
    int64_t cache_bytes = 0;      // RAM for experts, 0 = automatic
    int max_batch = 256;          // tokens computed together while reading a prompt
};

struct PhaseTimes {               // seconds
    double mix = 0, control = 0, project = 0, attention = 0, output = 0, router = 0, experts = 0, stall = 0, unembed = 0;
    double total() const { return mix + control + project + attention + output + router + experts + stall + unembed; }
};

class Engine final : public TokenModel {
public:
    enum class Want { None, Last, All };

    ~Engine() override;
    // progress (0..1) is called while the always-needed part of the model is read
    static std::unique_ptr<Engine> open(const EngineOptions& o, std::string& err, const std::function<void(double)>& progress = {});

    const InkCfg& cfg() const noexcept;
    const std::string& chat_template() const noexcept;
    int vocab() const noexcept override;
    int length() const noexcept override;
    int max_context() const noexcept override;
    int max_batch() const noexcept;

    // Appends n <= max_batch tokens.  logits: vocab() floats for Last, n * vocab() for All.  If it fails or is stopped the
    // context is as before.
    bool forward(const int32_t* tokens, int n, Want want, float* logits, std::string& err);
    bool feed(const int32_t* tokens, int n, float* logits, std::string& err, const std::function<bool(int)>& progress = {}) override;

    void clear() override;
    void mark() override;
    int marked() const noexcept override;
    bool rewind() override;

    void request_stop() noexcept override;
    void clear_stop() noexcept override;
    bool stop_requested() const noexcept override;

    // Call it before using the model again after a pause: brings back what Android has dropped of the part that every token needs.
    bool refresh(std::string& err);
    int64_t hot_bytes() const noexcept;          // size of that part

    void set_threads(int n);
    int threads() const noexcept;
    int max_threads() const noexcept;
    ExpertCache& cache() noexcept;
    PhaseTimes times() const noexcept;
    void reset_times() noexcept;

private:
    Engine();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ink2::tab
