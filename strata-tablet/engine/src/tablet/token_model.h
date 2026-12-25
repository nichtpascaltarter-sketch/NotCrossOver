// token_model.h - what the conversation code needs from a language model.
// MIT License - part of the Strata tablet port.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace ink2::tab {

class TokenModel {
public:
    virtual ~TokenModel() = default;

    virtual int vocab() const noexcept = 0;           // number of logits
    virtual int length() const noexcept = 0;          // tokens in the context
    virtual int max_context() const noexcept = 0;

    // Appends any number of tokens; logits (vocab() floats, may be nullptr) = after the last one.  progress(done) returns false to
    // stop.  If it fails or is stopped, the first length() tokens of the sequence are in the context.
    virtual bool feed(const int32_t* tokens, int n, float* logits, std::string& err, const std::function<bool(int)>& progress = {}) = 0;

    virtual void clear() = 0;                         // forget everything
    virtual void mark() = 0;                          // remember the current end of the context ...
    virtual int marked() const noexcept = 0;          // ... its length, or -1 ...
    virtual bool rewind() = 0;                        // ... and go back to it, however much was added since

    virtual void request_stop() noexcept = 0;         // from any thread: a running feed() returns false soon
    virtual void clear_stop() noexcept = 0;
    virtual bool stop_requested() const noexcept = 0;
};

}  // namespace ink2::tab
