// tokenizer_test.cpp - compares the tokenizer with token ids made by the original one (tools/make_tokenizer_vectors.py).
//   tokenizer_test inkling2.vocab VECTORS       file: for every case u32 bytes, text, u32 tokens, ids (little endian)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "tokenizer.h"

using namespace ink2::tab;

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: tokenizer_test inkling2.vocab VECTORS\n"); return 2; }
    auto read = [](const char* p) {
        std::ifstream f(p, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
    };
    const auto vocab = read(argv[1]), v = read(argv[2]);
    Tokenizer tok;
    std::string err;
    if (!tok.load(reinterpret_cast<const uint8_t*>(vocab.data()), vocab.size(), err)) { std::printf("%s\n", err.c_str()); return 1; }
    size_t at = 0, cases = 0, bad = 0, bytes = 0, tokens = 0;
    double busy = 0;
    auto u32 = [&] {
        uint32_t x = 0;
        if (at + 4 <= v.size()) std::memcpy(&x, v.data() + at, 4);
        at += 4;
        return x;
    };
    while (at < v.size()) {
        const uint32_t n = u32();
        const std::string text(v.data() + at, n);
        at += n;
        std::vector<int32_t> want(u32()), got;
        std::memcpy(want.data(), v.data() + at, want.size() * 4);
        at += want.size() * 4;
        const auto t0 = std::chrono::steady_clock::now();
        tok.encode(text, got);
        busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // and back, in small pieces like the app shows them
        std::string back;
        Utf8Joiner j;
        for (int32_t id : got) j.push(tok.bytes(id), back);
        j.flush(back);
        ++cases;
        bytes += n;
        tokens += got.size();
        if (got != want || back != text) {
            if (++bad <= 5) {
                std::printf("case %zu (%u bytes) differs: \"%.200s\"\n  want", cases, n, text.c_str());
                for (size_t i = 0; i < want.size() && i < 24; ++i) std::printf(" %d", want[i]);
                std::printf("\n  got ");
                for (size_t i = 0; i < got.size() && i < 24; ++i) std::printf(" %d", got[i]);
                std::printf("\n");
            }
        }
    }
    // broken UTF-8 must neither crash nor get lost silently
    std::vector<int32_t> ids;
    tok.encode(std::string("a\xFF\xC3\x28\xE2\x82 b\xF0\x9F\x98", 11), ids);
    std::string back;
    Utf8Joiner j;
    for (int32_t id : ids) j.push(tok.bytes(id), back);
    j.flush(back);
    if (back != "a\xEF\xBF\xBD\xEF\xBF\xBD(\xEF\xBF\xBD\xEF\xBF\xBD b\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD") { ++bad; std::printf("broken UTF-8 gives \"%s\"\n", back.c_str()); }
    std::printf("tokenizer_test: %zu cases, %zu bytes, %zu tokens, %.1f MB/s, %zu failed\n", cases, bytes, tokens, bytes / 1e6 / (busy > 0 ? busy : 1), bad);
    return bad ? 1 : 0;
}
