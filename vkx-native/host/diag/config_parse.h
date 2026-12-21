#pragma once

// Strict parsers for configuration values (environment variables, run.sh options, a config file). A value is read
// whole or refused with a reason; nothing is half-read, trimmed, or guessed ("=0" is never true, "12abc" is never 12).
// Header-only, no allocation but the option list's vector, and no events: the caller that refuses a value reports it
// (vkx-host's launch configuration refuses the run naming it; the timeline's timeline.bad_config keeps its default).

#include <cstdint>
#include <string_view>
#include <vector>

namespace diag::cfg {

enum class Error : uint8_t {
    none,      // read
    empty,     // "" (the caller decides whether empty means unset)
    syntax,    // not of the value's form: a sign, a space, a unit, a trailing character, an unknown word
    range,     // of the form but outside the caller's bounds, or past uint64_t
    duplicate, // an option list names one key twice
};

constexpr const char* error_name(Error e) {
    switch (e) {
    case Error::none:
        return "ok";
    case Error::empty:
        return "empty";
    case Error::syntax:
        return "syntax";
    case Error::range:
        return "range";
    case Error::duplicate:
        return "duplicate";
    }
    return "?";
}

namespace detail {
constexpr char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
}
constexpr bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i]))
            return false;
    return true;
}
// Decimal digits only, at least one; out = their value. syntax at any other character, range past uint64_t.
constexpr Error digits(std::string_view s, uint64_t& out) {
    if (s.empty())
        return Error::syntax;
    uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9')
            return Error::syntax;
        const uint64_t d = uint64_t(c - '0');
        if (v > (UINT64_MAX - d) / 10)
            return Error::range;
        v = v * 10 + d;
    }
    out = v;
    return Error::none;
}
} // namespace detail

// 1|true|on|yes -> true, 0|false|off|no -> false (any case). Anything else is syntax; out is unchanged on an error.
constexpr Error parse_bool(std::string_view s, bool& out) {
    if (s.empty())
        return Error::empty;
    for (const std::string_view t : {"1", "true", "on", "yes"})
        if (detail::iequals(s, t)) {
            out = true;
            return Error::none;
        }
    for (const std::string_view f : {"0", "false", "off", "no"})
        if (detail::iequals(s, f)) {
            out = false;
            return Error::none;
        }
    return Error::syntax;
}

// A decimal unsigned integer in [lo, hi]: digits only (no sign, space, "0x" or unit). out is unchanged on an error.
constexpr Error parse_u64(std::string_view s, uint64_t& out, uint64_t lo = 0, uint64_t hi = UINT64_MAX) {
    if (s.empty())
        return Error::empty;
    uint64_t v = 0;
    if (const Error e = detail::digits(s, v); e != Error::none)
        return e;
    if (v < lo || v > hi)
        return Error::range;
    out = v;
    return Error::none;
}

constexpr Error parse_u32(std::string_view s, uint32_t& out, uint32_t lo = 0, uint32_t hi = UINT32_MAX) {
    uint64_t v = 0;
    const Error e = parse_u64(s, v, lo, hi);
    if (e == Error::none)
        out = uint32_t(v);
    return e;
}

// A whole number of MiB in [lo_mib, hi_mib] (as parse_u64), returned in bytes. out_bytes is unchanged on an error.
constexpr Error parse_mib(std::string_view s, uint64_t& out_bytes, uint64_t lo_mib = 1,
                          uint64_t hi_mib = UINT64_MAX >> 20) {
    if (hi_mib > (UINT64_MAX >> 20))
        hi_mib = UINT64_MAX >> 20;
    uint64_t mib = 0;
    const Error e = parse_u64(s, mib, lo_mib, hi_mib);
    if (e == Error::none)
        out_bytes = mib << 20;
    return e;
}

// Seconds as "N" or "N.F" (1..9 fraction digits; no ".5", "5.", sign, exponent or unit), in [lo_ns, hi_ns], returned
// in nanoseconds. out_ns is unchanged on an error.
constexpr Error parse_seconds(std::string_view s, uint64_t& out_ns, uint64_t lo_ns = 0, uint64_t hi_ns = UINT64_MAX) {
    if (s.empty())
        return Error::empty;
    const size_t dot = s.find('.');
    uint64_t whole = 0, frac = 0;
    if (const Error e = detail::digits(s.substr(0, dot), whole); e != Error::none)
        return e;
    if (dot != std::string_view::npos) {
        const std::string_view f = s.substr(dot + 1);
        if (f.empty() || f.size() > 9)
            return Error::syntax;
        if (const Error e = detail::digits(f, frac); e != Error::none)
            return e;
        for (size_t i = f.size(); i < 9; ++i)
            frac *= 10;
    }
    constexpr uint64_t kNs = 1'000'000'000ull;
    if (whole > (UINT64_MAX - frac) / kNs)
        return Error::range;
    const uint64_t ns = whole * kNs + frac;
    if (ns < lo_ns || ns > hi_ns)
        return Error::range;
    out_ns = ns;
    return Error::none;
}

// One item of an option list: "key=value" (has_value; the value may not be empty) or a bare "key" (a flag).
struct Option {
    std::string_view key;
    std::string_view value;
    bool has_value = false;
};

// "k=v,k2=v2,flag": items split at ','; a key is [A-Za-z0-9_.-]+, a value is any non-empty text without ','. The
// views point into `text`, which must outlive them. "" is an empty list. An empty item (",", "a,,b", "a,"), an empty
// key or value, or a bad key character is syntax; a key named twice is duplicate. On an error out is left empty and
// *bad (when given) is the offending item.
inline Error parse_options(std::string_view text, std::vector<Option>& out, std::string_view* bad = nullptr) {
    out.clear();
    if (text.empty())
        return Error::none;
    auto fail = [&](Error e, std::string_view item) {
        out.clear();
        if (bad)
            *bad = item;
        return e;
    };
    size_t at = 0;
    while (true) {
        const size_t comma = text.find(',', at);
        const std::string_view item = text.substr(at, comma == std::string_view::npos ? text.npos : comma - at);
        const size_t eq = item.find('=');
        Option o;
        o.key = item.substr(0, eq);
        if (eq != std::string_view::npos) {
            o.value = item.substr(eq + 1);
            o.has_value = true;
            if (o.value.empty())
                return fail(Error::syntax, item);
        }
        if (o.key.empty())
            return fail(Error::syntax, item);
        for (const char c : o.key) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                            c == '.' || c == '-';
            if (!ok)
                return fail(Error::syntax, item);
        }
        for (const Option& seen : out)
            if (seen.key == o.key)
                return fail(Error::duplicate, item);
        out.push_back(o);
        if (comma == std::string_view::npos)
            return Error::none;
        at = comma + 1;
    }
}

} // namespace diag::cfg
