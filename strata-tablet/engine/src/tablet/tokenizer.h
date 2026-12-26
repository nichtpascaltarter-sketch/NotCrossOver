// tokenizer.h - the byte-level BPE tokenizer of Inkling-2-Mini (o200k family), same token ids as its tokenizer.json.
// MIT License - part of the Strata tablet port.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ink2::tab {

// special tokens (added_tokens of tokenizer.json); tools/make_tokenizer_data.py checks them
namespace special {
constexpr int32_t end_of_text = 199999;
constexpr int32_t message_user = 200000;
constexpr int32_t message_model = 200001;
constexpr int32_t message_system = 200002;
constexpr int32_t message_tool = 200003;
constexpr int32_t content_text = 200004;
constexpr int32_t end_sampling = 200006;      // the model has finished its turn
constexpr int32_t content_thinking = 200008;
constexpr int32_t end_message = 200010;
constexpr int32_t first = 199998, last = 200057;
}  // namespace special

class Tokenizer {
public:
    // data = contents of inkling2.vocab (tools/make_tokenizer_data.py)
    bool load(const uint8_t* data, size_t size, std::string& err);
    bool loaded() const noexcept { return !start_.empty(); }
    int size() const noexcept { return static_cast<int>(start_.size()) - 1; }

    // Appends the tokens of UTF-8 text.  Text that looks like a special token stays ordinary text.
    void encode(std::string_view text, std::vector<int32_t>& out) const;
    // the bytes of an ordinary token (part of a character is possible); empty for special tokens
    std::string_view bytes(int32_t id) const noexcept;

private:
    int32_t find(const char* p, size_t n) const noexcept;       // -1: no such token
    void encode_piece(const char* p, size_t n, std::vector<int32_t>& out) const;

    std::string pool_;
    std::vector<uint32_t> start_;                               // token i = pool_[start_[i] .. start_[i + 1])
    std::vector<int32_t> table_;                                // open addressing, power of two, -1 = empty
    size_t longest_ = 0;
};

// Collects bytes until they form complete UTF-8 characters.
class Utf8Joiner {
public:
    // appends the bytes and moves everything that is complete to out; invalid bytes become U+FFFD
    void push(std::string_view bytes, std::string& out);
    void flush(std::string& out);                               // end of text: what is left becomes U+FFFD

private:
    void take(std::string& out, bool all);
    std::string rest_;
};

}  // namespace ink2::tab
