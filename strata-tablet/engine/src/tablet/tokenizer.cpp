// tokenizer.cpp - see tokenizer.h
// MIT License - part of the Strata tablet port.
#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <queue>

namespace ink2::tab {
namespace {

// ---- characters ----

// Classes of the splitting rule.  Both = letters without case (Lm, Lo), which count as upper and as lower case.
enum : uint8_t { Other = 0, Upper = 1, Lower = 2, Both = 3, Mark = 4, Number = 5, Space = 6, NewLine = 7 };

const uint32_t kRanges[] = {
#include "unicode_classes.inc"
};

uint8_t char_class(uint32_t c) noexcept {
    if (c == '\r' || c == '\n') return NewLine;
    const uint32_t* r = std::upper_bound(std::begin(kRanges), std::end(kRanges), c << 3 | 7u);
    return static_cast<uint8_t>(r[-1] & 7u);
}

struct Ascii {
    uint8_t cls[128];
    Ascii() { for (uint32_t c = 0; c < 128; ++c) cls[c] = char_class(c); }
};

// one character at p; invalid bytes are read as single characters of class Other
uint32_t next_char(const char* p, const char* end, int& len) noexcept {
    const auto b = [&](int i) { return static_cast<uint8_t>(p[i]); };
    const auto more = [&](int n) {
        if (end - p < n) return false;
        for (int i = 1; i < n; ++i) if ((b(i) & 0xC0) != 0x80) return false;
        return true;
    };
    const uint8_t c = b(0);
    len = 1;
    if (c < 0x80) return c;
    if (c >= 0xC2 && c < 0xE0 && more(2)) { len = 2; return (c & 0x1Fu) << 6 | (b(1) & 0x3Fu); }
    if (c >= 0xE0 && c < 0xF0 && more(3)) {
        const uint32_t v = (c & 0x0Fu) << 12 | (b(1) & 0x3Fu) << 6 | (b(2) & 0x3Fu);
        if (v >= 0x800 && (v < 0xD800 || v >= 0xE000)) { len = 3; return v; }
    }
    if (c >= 0xF0 && c < 0xF5 && more(4)) {
        const uint32_t v = (c & 0x07u) << 18 | (b(1) & 0x3Fu) << 12 | (b(2) & 0x3Fu) << 6 | (b(3) & 0x3Fu);
        if (v >= 0x10000 && v < 0x110000) { len = 4; return v; }
    }
    return 0xFFFFFFFFu;
}

// ---- the splitting rule ----
//
//   P = [^\r\n\p{L}\p{N}]   U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]   L = [\p{Ll}\p{Lm}\p{Lo}\p{M}]   C = (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   P?U*L+C | P?U+L*C | \p{N}{1,3} | ' '?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
class Splitter {
public:
    explicit Splitter(std::string_view text) {
        static const Ascii ascii;
        cls_.reserve(text.size() + 1);
        at_.reserve(text.size() + 1);
        const char *p = text.data(), *end = p + text.size();
        chars_ = text.data();
        while (p < end) {
            int len;
            const uint32_t c = next_char(p, end, len);
            cls_.push_back(c < 128 ? ascii.cls[c] : c == 0xFFFFFFFFu ? static_cast<uint8_t>(Other) : char_class(c));
            at_.push_back(static_cast<uint32_t>(p - text.data()));
            p += len;
        }
        at_.push_back(static_cast<uint32_t>(text.size()));
        n_ = static_cast<int>(cls_.size());
    }

    bool next(size_t& begin, size_t& end) {
        if (i_ >= n_) return false;
        const int e = match(i_);
        begin = at_[static_cast<size_t>(i_)];
        end = at_[static_cast<size_t>(e)];
        i_ = e;
        return true;
    }

private:
    uint8_t cls(int i) const noexcept { return cls_[static_cast<size_t>(i)]; }
    char byte(int i) const noexcept { return chars_[at_[static_cast<size_t>(i)]]; }          // enough for ASCII comparisons
    bool up(int i) const noexcept { return i < n_ && (cls(i) == Upper || cls(i) == Both || cls(i) == Mark); }
    bool low(int i) const noexcept { return i < n_ && (cls(i) == Lower || cls(i) == Both || cls(i) == Mark); }

    int contraction(int i) const noexcept {
        if (i + 1 >= n_ || byte(i) != '\'') return i;
        auto letter = [&](int k) -> char {
            if (k >= n_) return 0;
            const char* p = chars_ + at_[static_cast<size_t>(k)];
            if (static_cast<uint8_t>(p[0]) == 0xC5 && at_[static_cast<size_t>(k) + 1] - at_[static_cast<size_t>(k)] == 2 && static_cast<uint8_t>(p[1]) == 0xBF) return 's';      // the long s folds to s
            return p[0] >= 'A' && p[0] <= 'Z' ? static_cast<char>(p[0] + 32) : p[0];
        };
        const char a = letter(i + 1);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        const char b = letter(i + 2);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        return i;
    }

    // U*L+ : end, or -1
    int lower_word(int p) const noexcept {
        int q = p;
        while (up(q)) ++q;
        int r = q;
        while (low(r)) ++r;
        if (r > q) return r;
        while (q > p) if (cls(--q) != Upper) return q + 1;      // U* gives characters back until one of them also fits L
        return -1;
    }
    // U+L*
    int upper_word(int p) const noexcept {
        int q = p;
        while (up(q)) ++q;
        if (q == p) return -1;
        while (low(q)) ++q;
        return q;
    }

    int match(int i) const noexcept {
        const uint8_t c = cls(i);
        const bool prefix = c == Other || c == Mark || c == Space;
        int e;
        if (prefix && (e = lower_word(i + 1)) > 0) return contraction(e);
        if ((e = lower_word(i)) > 0) return contraction(e);
        if (prefix && (e = upper_word(i + 1)) > 0) return contraction(e);
        if ((e = upper_word(i)) > 0) return contraction(e);
        if (c == Number) {
            for (e = i + 1; e < i + 3 && e < n_ && cls(e) == Number;) ++e;
            return e;
        }
        auto symbol = [&](int k) { return k < n_ && (cls(k) == Other || cls(k) == Mark); };
        const int s = byte(i) == ' ' && symbol(i + 1) ? i + 1 : i;
        if (symbol(s)) {
            for (e = s + 1; symbol(e);) ++e;
            while (e < n_ && (cls(e) == NewLine || byte(e) == '/')) ++e;
            return e;
        }
        int last = -1;                                          // white space: up to the last line break, or all but the last blank
        for (e = i; e < n_ && (cls(e) == Space || cls(e) == NewLine); ++e) if (cls(e) == NewLine) last = e;
        if (last >= 0) return last + 1;
        return e == n_ || e == i + 1 ? std::max(e, i + 1) : e - 1;
    }

    std::vector<uint8_t> cls_;
    std::vector<uint32_t> at_;
    const char* chars_ = nullptr;
    int n_ = 0, i_ = 0;
};

uint32_t hash_bytes(const char* p, size_t n) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    uint64_t v = 0;
    std::memcpy(&v, p, n);
    h = (h ^ v) * 0xC4CEB9FE1A85EC53ull;
    return static_cast<uint32_t>(h ^ (h >> 29));
}

}  // namespace

bool Tokenizer::load(const uint8_t* data, size_t size, std::string& err) {
    err = "the vocabulary file is damaged";
    if (size < 8 || std::memcmp(data, "STKV", 4) != 0) return false;
    uint32_t n;
    std::memcpy(&n, data + 4, 4);
    if (n < 256 || n > (1u << 18)) return false;
    std::string pool;
    std::vector<uint32_t> start;
    pool.reserve(size);
    start.reserve(n + 1);
    size_t at = 8, longest = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (at >= size || at + 1 + data[at] > size || data[at] == 0) return false;
        start.push_back(static_cast<uint32_t>(pool.size()));
        pool.append(reinterpret_cast<const char*>(data) + at + 1, data[at]);
        longest = std::max<size_t>(longest, data[at]);
        at += 1u + data[at];
    }
    if (at != size) return false;
    start.push_back(static_cast<uint32_t>(pool.size()));
    pool_ = std::move(pool);
    start_ = std::move(start);
    longest_ = longest;
    size_t cap = 1;
    while (cap < static_cast<size_t>(n) * 2) cap <<= 1;
    table_.assign(cap, -1);
    for (uint32_t i = 0; i < n; ++i) {
        const std::string_view b = bytes(static_cast<int32_t>(i));
        size_t h = hash_bytes(b.data(), b.size()) & (cap - 1);
        while (table_[h] >= 0) h = (h + 1) & (cap - 1);
        table_[h] = static_cast<int32_t>(i);
    }
    for (int b = 0; b < 256; ++b) {                             // every byte must be a token, otherwise some texts could not be written
        const char ch = static_cast<char>(b);
        if (find(&ch, 1) < 0) { start_.clear(); return false; }
    }
    err.clear();
    return true;
}

std::string_view Tokenizer::bytes(int32_t id) const noexcept {
    if (id < 0 || id >= size()) return {};
    const size_t a = start_[static_cast<size_t>(id)];
    return std::string_view(pool_).substr(a, start_[static_cast<size_t>(id) + 1] - a);
}

int32_t Tokenizer::find(const char* p, size_t n) const noexcept {
    if (n > longest_) return -1;
    const size_t mask = table_.size() - 1;
    for (size_t h = hash_bytes(p, n) & mask;; h = (h + 1) & mask) {
        const int32_t id = table_[h];
        if (id < 0) return -1;
        const std::string_view b = bytes(id);
        if (b.size() == n && std::memcmp(b.data(), p, n) == 0) return id;
    }
}

// Byte pair encoding.  The order of the merges is that of (id of the result, id of the left part), then from left to right.
void Tokenizer::encode_piece(const char* p, size_t n, std::vector<int32_t>& out) const {
    if (const int32_t whole = find(p, n); whole >= 0) {
        out.push_back(whole);
        return;
    }
    struct Part { int32_t id; int start, len, prev, next; };
    struct Merge {
        uint64_t key;
        int at, len;
        bool operator<(const Merge& o) const noexcept { return key != o.key ? key > o.key : at > o.at; }        // smallest on top
    };
    std::vector<Part> part(n);
    std::priority_queue<Merge> todo;
    auto offer = [&](int i) {
        const int j = i < 0 ? -1 : part[static_cast<size_t>(i)].next;
        if (j < 0) return;
        const Part &a = part[static_cast<size_t>(i)], &b = part[static_cast<size_t>(j)];
        const int32_t id = find(p + a.start, static_cast<size_t>(a.len + b.len));
        if (id >= 0) todo.push({static_cast<uint64_t>(id) << 20 | static_cast<uint64_t>(a.id), i, a.len + b.len});
    };
    const int m = static_cast<int>(n);
    for (int i = 0; i < m; ++i) part[static_cast<size_t>(i)] = {find(p + i, 1), i, 1, i - 1, i + 1 < m ? i + 1 : -1};
    for (int i = 0; i + 1 < m; ++i) offer(i);
    while (!todo.empty()) {
        const Merge t = todo.top();
        todo.pop();
        Part& a = part[static_cast<size_t>(t.at)];
        if (a.len == 0 || a.next < 0) continue;                                         // merged into its neighbour in the meantime
        Part& b = part[static_cast<size_t>(a.next)];
        if (a.len + b.len != t.len || (t.key & 0xFFFFFu) != static_cast<uint64_t>(a.id)) continue;
        a.id = static_cast<int32_t>(t.key >> 20);
        a.len += b.len;
        b.len = 0;
        a.next = b.next;
        if (a.next >= 0) part[static_cast<size_t>(a.next)].prev = t.at;
        offer(a.prev);
        offer(t.at);
    }
    for (int i = 0; i >= 0; i = part[static_cast<size_t>(i)].next) out.push_back(part[static_cast<size_t>(i)].id);
}

void Tokenizer::encode(std::string_view text, std::vector<int32_t>& out) const {
    Splitter s(text);
    for (size_t a, b; s.next(a, b);) encode_piece(text.data() + a, b - a, out);
}

// ---- text out ----

void Utf8Joiner::take(std::string& out, bool all) {
    const char *p = rest_.data(), *end = p + rest_.size();
    while (p < end) {
        int len;
        if (next_char(p, end, len) != 0xFFFFFFFFu) {
            out.append(p, static_cast<size_t>(len));
            p += len;
            continue;
        }
        // not (yet) a character: wait for more bytes if this can still become one
        const uint8_t c = static_cast<uint8_t>(*p);
        const int need = c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 1;
        bool open = !all && end - p < need;
        for (const char* q = p + 1; open && q < end; ++q) open = (static_cast<uint8_t>(*q) & 0xC0) == 0x80;
        if (open) break;
        out += "\xEF\xBF\xBD";
        ++p;
    }
    rest_.erase(0, static_cast<size_t>(p - rest_.data()));
}
void Utf8Joiner::push(std::string_view bytes, std::string& out) {
    rest_.append(bytes);
    take(out, false);
}
void Utf8Joiner::flush(std::string& out) { take(out, true); }

}  // namespace ink2::tab
