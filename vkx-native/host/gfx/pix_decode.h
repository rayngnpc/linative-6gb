#pragma once

// Zero-allocation, bounds-checked PIX3 binary event marker decoder for Xbox Series / D3D12
// (BeginEvent / SetMarker / InsertGpuMarker).
//
// Wire formats verified against Microsoft GDK 2026.10:
//   - pix3.h / Scarlett/pix3_xbox.h
//   - pixeventscommon.h (v2 header bitfields, PIXEncodeStringInfo, metadata flags)
//   - pixevents.h (PIXCopyStringArgument, PIXCopyEventArgument, scalar/float/string encoding)
//
// No dynamic memory allocation; safe on arbitrary, truncated, unterminated, or malformed blobs.

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace host::gfx::pix {

// D3D12 BeginEvent / SetMarker Metadata values (GDK pix3.h / d3d12_xs.h).
inline constexpr uint32_t kMetadataPlainAnsi = 0u;
inline constexpr uint32_t kMetadataPlainUnicode = 1u;
inline constexpr uint32_t kMetadataPix3BlobV1 = 2u;       // WINPIX_EVENT_PIX3BLOB_VERSION
inline constexpr uint32_t kMetadataPix3BlobV2 = 6345127u; // WINPIX_EVENT_PIX3BLOB_V2 (0x0060D1E7)

// PIX3 v2 header bitfield layout (GDK pixeventscommon.h):
//   [6:0]   eventSize      (7 bits, count of 64-bit QWORDs including header; max 127)
//   [11:7]  eventType      (5 bits: 0 = EndEvent, 1 = BeginEvent, 2 = SetMarker)
//   [19:12] eventMetadata  (8 bits: bit0=ON_CONTEXT, bit1=STRING_IS_ANSI, bits[7:4]=color)
//   [63:20] timestamp      (44 bits; 0 for GPU markers)
inline constexpr uint64_t kV2SizeMask = 0x7Full;
inline constexpr uint32_t kV2TypeShift = 7u;
inline constexpr uint64_t kV2TypeMask = 0x1Full;
inline constexpr uint32_t kV2MetaShift = 12u;
inline constexpr uint64_t kV2MetaMask = 0xFFull;
inline constexpr uint32_t kV2TimestampShift = 20u;

// PIX3 v2 metadata flags (GDK pixeventscommon.h).
inline constexpr uint8_t kMetaOnContext = 0x01u;     // PIX_EVENT_METADATA_ON_CONTEXT
inline constexpr uint8_t kMetaStringIsAnsi = 0x02u;  // PIX_EVENT_METADATA_STRING_IS_ANSI
inline constexpr uint8_t kMetaColorMask = 0xF0u;     // top nibble: 0xF0 = explicit ARGB QWORD follows, else index 0..7
inline constexpr uint8_t kMetaHasColor = 0xF0u;      // PIX_EVENT_METADATA_HAS_COLOR
inline constexpr uint8_t kMetaIndexColorMask = 0x7u; // (meta >> 4) & 7

// PIXEncodeStringInfo QWORD layout (GDK pixeventscommon.h):
//   [63:60] alignment      (4 bits)
//   [59:55] copyChunkSize  (5 bits, bytes per chunk; 8 for UINT64, 0 for nullptr)
//   [54]    isANSI         (1 bit: 1 = ANSI/UTF-8, 0 = UTF-16LE)
//   [53]    isShortcut     (1 bit)
inline constexpr uint32_t kStrInfoChunkShift = 55u;
inline constexpr uint64_t kStrInfoChunkMask = 0x1Full;
inline constexpr uint64_t kStrInfoIsAnsiBit = 1ull << 54u;

enum class EventType : uint8_t {
    EndEvent = 0,
    BeginEvent = 1,
    SetMarker = 2,
    Unknown = 255,
};

struct DecodedEvent {
    EventType type = EventType::Unknown;
    uint32_t color_argb = 0;         // Explicit 32-bit ARGB color when has_explicit_color is true
    bool has_explicit_color = false; // False => index color in color_index (or plain uncolored event)
    uint8_t color_index = 0;         // 0..7 when v2 index color is used
    uint64_t timestamp = 0;          // 44-bit PIX timestamp (0 for GPU markers)
    size_t text_len = 0;             // Bytes written to out_buf (excluding NUL terminator)
    bool truncated = false;          // True if output buffer or input packet was truncated
    bool ok = false;                 // True if header/payload was valid
};

namespace detail {

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Bounded zero-allocation UTF-8 writer that always NUL-terminates when cap > 0.
struct BoundedWriter {
    char* buf = nullptr;
    size_t cap = 0;
    size_t len = 0;
    bool truncated = false;

    void put_char(char c) noexcept {
        if (cap > 1 && len + 1 < cap) {
            buf[len++] = c;
        } else {
            truncated = true;
        }
    }

    void put_bytes(const char* s, size_t n) noexcept {
        if (!s || n == 0) {
            return;
        }
        if (cap <= 1 || len + 1 >= cap) {
            truncated = true;
            return;
        }
        const size_t avail = cap - 1 - len;
        const size_t take = (n <= avail) ? n : avail;
        if (take > 0) {
            std::memcpy(buf + len, s, take);
            len += take;
        }
        if (take < n) {
            truncated = true;
        }
    }

    void put_cstr(const char* s) noexcept {
        if (s) {
            put_bytes(s, std::strlen(s));
        }
    }

    void put_repeat(char c, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            if (cap <= 1 || len + 1 >= cap) {
                truncated = true;
                return;
            }
            buf[len++] = c;
        }
    }

    // Encodes one Unicode scalar value as UTF-8 (invalid/surrogate code points become U+FFFD).
    void put_codepoint(uint32_t cp) noexcept {
        if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            cp = 0xFFFDu;
        }
        char tmp[4];
        size_t n = 0;
        if (cp < 0x80u) {
            tmp[0] = static_cast<char>(cp);
            n = 1;
        } else if (cp < 0x800u) {
            tmp[0] = static_cast<char>(0xC0u | (cp >> 6));
            tmp[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 2;
        } else if (cp < 0x10000u) {
            tmp[0] = static_cast<char>(0xE0u | (cp >> 12));
            tmp[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            tmp[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 3;
        } else {
            tmp[0] = static_cast<char>(0xF0u | (cp >> 18));
            tmp[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
            tmp[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            tmp[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
            n = 4;
        }
        put_bytes(tmp, n);
    }

    void finish() noexcept {
        if (buf && cap > 0) {
            buf[len < cap ? len : cap - 1] = '\0';
        }
    }
};

// Reads a QWORD-packed NUL-terminated ANSI or UTF-16LE string from [qwords, end_qwords),
// writing UTF-8 into `dst` and advancing `cur` past the terminating QWORD (matching
// PIXCopyStringArgument's whole-QWORD stepping, while ignoring trailing garbage bytes
// after the first NUL inside the final QWORD). Returns false if no NUL was found before end.
inline bool read_qword_string(const uint8_t* base, size_t& cur_qw, size_t end_qw, bool is_ansi, BoundedWriter& dst,
                              size_t max_chars = ~size_t{0}) noexcept {
    if (cur_qw >= end_qw) {
        return false;
    }
    if (is_ansi) {
        size_t emitted = 0;
        while (cur_qw < end_qw) {
            const uint8_t* p = base + cur_qw * 8u;
            ++cur_qw;
            for (size_t b = 0; b < 8u; ++b) {
                if (p[b] == 0) {
                    return true;
                }
                if (emitted < max_chars) {
                    dst.put_char(static_cast<char>(p[b]));
                    ++emitted;
                }
            }
        }
        return false;
    }

    // UTF-16LE (4 code units per QWORD).
    size_t emitted = 0;
    uint16_t pending_hi = 0;
    while (cur_qw < end_qw) {
        const uint8_t* p = base + cur_qw * 8u;
        ++cur_qw;
        for (size_t u = 0; u < 4u; ++u) {
            const uint16_t cu = load_u16_le(p + u * 2u);
            if (cu == 0) {
                if (pending_hi != 0 && emitted < max_chars) {
                    dst.put_codepoint(0xFFFDu);
                }
                return true;
            }
            if (pending_hi != 0) {
                if (cu >= 0xDC00u && cu <= 0xDFFFu) {
                    const uint32_t cp =
                        0x10000u + ((static_cast<uint32_t>(pending_hi - 0xD800u) << 10u) | (cu - 0xDC00u));
                    if (emitted < max_chars) {
                        dst.put_codepoint(cp);
                        ++emitted;
                    }
                    pending_hi = 0;
                    continue;
                }
                if (emitted < max_chars) {
                    dst.put_codepoint(0xFFFDu);
                    ++emitted;
                }
                pending_hi = 0;
            }
            if (cu >= 0xD800u && cu <= 0xDBFFu) {
                pending_hi = cu;
            } else if (cu >= 0xDC00u && cu <= 0xDFFFu) {
                if (emitted < max_chars) {
                    dst.put_codepoint(0xFFFDu);
                    ++emitted;
                }
            } else {
                if (emitted < max_chars) {
                    dst.put_codepoint(cu);
                    ++emitted;
                }
            }
        }
    }
    if (pending_hi != 0 && emitted < max_chars) {
        dst.put_codepoint(0xFFFDu);
    }
    return false;
}

// Formats a PIX format string (already decoded into UTF-8 `fmt[0..fmt_len)`) using the remaining
// argument QWORDs in [arg_qw, end_qw) into `out`.
inline void format_pix_args(const char* fmt, size_t fmt_len, const uint8_t* base, size_t& arg_qw, size_t end_qw,
                            BoundedWriter& out) noexcept {
    auto next_qw = [&](uint64_t& val) noexcept -> bool {
        if (arg_qw >= end_qw) {
            out.truncated = true;
            return false;
        }
        val = load_u64_le(base + arg_qw * 8u);
        ++arg_qw;
        return true;
    };

    size_t i = 0;
    while (i < fmt_len) {
        if (fmt[i] != '%') {
            const size_t start = i;
            while (i < fmt_len && fmt[i] != '%') {
                ++i;
            }
            out.put_bytes(fmt + start, i - start);
            continue;
        }
        const size_t pct_pos = i++;
        if (i >= fmt_len) {
            out.put_char('%');
            break;
        }
        if (fmt[i] == '%') {
            out.put_char('%');
            ++i;
            continue;
        }

        // Parse flags: '-', '+', ' ', '#', '0'
        bool flag_left = false;
        char spec_buf[64];
        size_t sp = 0;
        spec_buf[sp++] = '%';
        while (i < fmt_len && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0')) {
            if (fmt[i] == '-') {
                flag_left = true;
            }
            if (sp + 8 < sizeof(spec_buf)) {
                spec_buf[sp++] = fmt[i];
            }
            ++i;
        }

        // Parse width (literal digits or '*')
        int width = 0;
        bool has_width = false;
        if (i < fmt_len && fmt[i] == '*') {
            ++i;
            uint64_t wq = 0;
            if (!next_qw(wq)) {
                out.put_cstr("<?>");
                break;
            }
            int wv = static_cast<int>(static_cast<int64_t>(wq));
            if (wv < 0) {
                flag_left = true;
                wv = (wv == INT32_MIN) ? 256 : -wv;
            }
            if (wv > 256) {
                wv = 256;
            }
            width = wv;
            has_width = true;
            const int wn = std::snprintf(spec_buf + sp, sizeof(spec_buf) - sp, "%d", width);
            if (wn > 0 && sp + static_cast<size_t>(wn) + 8 < sizeof(spec_buf)) {
                sp += static_cast<size_t>(wn);
            }
        } else {
            while (i < fmt_len && fmt[i] >= '0' && fmt[i] <= '9') {
                has_width = true;
                if (width < 256) {
                    width = width * 10 + (fmt[i] - '0');
                }
                if (sp + 8 < sizeof(spec_buf)) {
                    spec_buf[sp++] = fmt[i];
                }
                ++i;
            }
            if (width > 256) {
                width = 256;
            }
        }

        // Parse optional precision ('.' followed by digits or '*')
        int prec = -1;
        if (i < fmt_len && fmt[i] == '.') {
            ++i;
            if (sp + 8 < sizeof(spec_buf)) {
                spec_buf[sp++] = '.';
            }
            if (i < fmt_len && fmt[i] == '*') {
                ++i;
                uint64_t pq = 0;
                if (!next_qw(pq)) {
                    out.put_cstr("<?>");
                    break;
                }
                int pv = static_cast<int>(static_cast<int64_t>(pq));
                if (pv < 0) {
                    pv = 0;
                }
                if (pv > 256) {
                    pv = 256;
                }
                prec = pv;
                const int pn = std::snprintf(spec_buf + sp, sizeof(spec_buf) - sp, "%d", prec);
                if (pn > 0 && sp + static_cast<size_t>(pn) + 8 < sizeof(spec_buf)) {
                    sp += static_cast<size_t>(pn);
                }
            } else {
                prec = 0;
                while (i < fmt_len && fmt[i] >= '0' && fmt[i] <= '9') {
                    if (prec < 256) {
                        prec = prec * 10 + (fmt[i] - '0');
                    }
                    if (sp + 8 < sizeof(spec_buf)) {
                        spec_buf[sp++] = fmt[i];
                    }
                    ++i;
                }
                if (prec > 256) {
                    prec = 256;
                }
            }
        }

        // Parse length modifier: hh, h, ll, l, z, t, j, I64, I32, I, w
        enum class LenMod : uint8_t { Default, HH, H, L, LL };
        LenMod len_mod = LenMod::Default;
        if (i < fmt_len) {
            if (fmt[i] == 'h') {
                ++i;
                if (i < fmt_len && fmt[i] == 'h') {
                    ++i;
                    len_mod = LenMod::HH;
                } else {
                    len_mod = LenMod::H;
                }
            } else if (fmt[i] == 'l') {
                ++i;
                if (i < fmt_len && fmt[i] == 'l') {
                    ++i;
                    len_mod = LenMod::LL;
                } else {
                    len_mod = LenMod::L;
                }
            } else if (fmt[i] == 'z' || fmt[i] == 't' || fmt[i] == 'j') {
                ++i;
                len_mod = LenMod::LL;
            } else if (fmt[i] == 'I') {
                ++i;
                if (i + 1 < fmt_len && fmt[i] == '6' && fmt[i + 1] == '4') {
                    i += 2;
                    len_mod = LenMod::LL;
                } else if (i + 1 < fmt_len && fmt[i] == '3' && fmt[i + 1] == '2') {
                    i += 2;
                    len_mod = LenMod::Default;
                } else {
                    len_mod = LenMod::LL;
                }
            } else if (fmt[i] == 'w') {
                ++i;
                len_mod = LenMod::L;
            }
        }

        if (i >= fmt_len) {
            out.put_bytes(fmt + pct_pos, fmt_len - pct_pos);
            break;
        }

        const char conv = fmt[i++];
        switch (conv) {
        case 'd':
        case 'i': {
            uint64_t q = 0;
            if (!next_qw(q)) {
                out.put_cstr("<?>");
                break;
            }
            int64_t sval = static_cast<int64_t>(q);
            if (len_mod == LenMod::HH) {
                sval = static_cast<int8_t>(q);
            } else if (len_mod == LenMod::H) {
                sval = static_cast<int16_t>(q);
            } else if (len_mod == LenMod::Default || len_mod == LenMod::L) {
                // On Windows/Xbox x64, both int and long are 32-bit; PIX sign-extends INT32 to INT64.
                sval = static_cast<int32_t>(q);
            }
            if (sp + 4 < sizeof(spec_buf)) {
                spec_buf[sp++] = 'l';
                spec_buf[sp++] = 'l';
                spec_buf[sp++] = conv;
                spec_buf[sp] = '\0';
            }
            char num_buf[320];
            const int n = std::snprintf(num_buf, sizeof(num_buf), spec_buf, static_cast<long long>(sval));
            if (n > 0) {
                const size_t len =
                    static_cast<size_t>(n) < sizeof(num_buf) ? static_cast<size_t>(n) : sizeof(num_buf) - 1;
                out.put_bytes(num_buf, len);
            }
            break;
        }
        case 'u':
        case 'o':
        case 'x':
        case 'X': {
            uint64_t q = 0;
            if (!next_qw(q)) {
                out.put_cstr("<?>");
                break;
            }
            uint64_t uval = q;
            if (len_mod == LenMod::HH) {
                uval = static_cast<uint8_t>(q);
            } else if (len_mod == LenMod::H) {
                uval = static_cast<uint16_t>(q);
            } else if (len_mod == LenMod::Default || len_mod == LenMod::L) {
                uval = static_cast<uint32_t>(q);
            }
            if (sp + 4 < sizeof(spec_buf)) {
                spec_buf[sp++] = 'l';
                spec_buf[sp++] = 'l';
                spec_buf[sp++] = conv;
                spec_buf[sp] = '\0';
            }
            char num_buf[320];
            const int n = std::snprintf(num_buf, sizeof(num_buf), spec_buf, static_cast<unsigned long long>(uval));
            if (n > 0) {
                const size_t len =
                    static_cast<size_t>(n) < sizeof(num_buf) ? static_cast<size_t>(n) : sizeof(num_buf) - 1;
                out.put_bytes(num_buf, len);
            }
            break;
        }
        case 'f':
        case 'F':
        case 'e':
        case 'E':
        case 'g':
        case 'G':
        case 'a':
        case 'A': {
            uint64_t q = 0;
            if (!next_qw(q)) {
                out.put_cstr("<?>");
                break;
            }
            double dval = 0.0;
            std::memcpy(&dval, &q, sizeof(dval));
            if (sp + 2 < sizeof(spec_buf)) {
                spec_buf[sp++] = conv;
                spec_buf[sp] = '\0';
            }
            char num_buf[384];
            const int n = std::snprintf(num_buf, sizeof(num_buf), spec_buf, dval);
            if (n > 0) {
                const size_t len =
                    static_cast<size_t>(n) < sizeof(num_buf) ? static_cast<size_t>(n) : sizeof(num_buf) - 1;
                out.put_bytes(num_buf, len);
            }
            break;
        }
        case 'p': {
            uint64_t q = 0;
            if (!next_qw(q)) {
                out.put_cstr("<?>");
                break;
            }
            char ptr_buf[48];
            const int n = std::snprintf(ptr_buf, sizeof(ptr_buf), "0x%016" PRIX64, q);
            if (n > 0) {
                const size_t len = static_cast<size_t>(n);
                if (has_width && static_cast<size_t>(width) > len && !flag_left) {
                    out.put_repeat(' ', static_cast<size_t>(width) - len);
                }
                out.put_bytes(ptr_buf, len);
                if (has_width && static_cast<size_t>(width) > len && flag_left) {
                    out.put_repeat(' ', static_cast<size_t>(width) - len);
                }
            }
            break;
        }
        case 'c':
        case 'C': {
            uint64_t q = 0;
            if (!next_qw(q)) {
                out.put_cstr("<?>");
                break;
            }
            if (has_width && width > 1 && !flag_left) {
                out.put_repeat(' ', static_cast<size_t>(width - 1));
            }
            if (conv == 'C' || len_mod == LenMod::L) {
                out.put_codepoint(static_cast<uint32_t>(q & 0xFFFFu));
            } else {
                out.put_char(static_cast<char>(q & 0xFFu));
            }
            if (has_width && width > 1 && flag_left) {
                out.put_repeat(' ', static_cast<size_t>(width - 1));
            }
            break;
        }
        case 's':
        case 'S': {
            uint64_t str_info = 0;
            if (!next_qw(str_info)) {
                out.put_cstr("<?>");
                break;
            }
            char arg_buf[512];
            BoundedWriter arg_w{arg_buf, sizeof(arg_buf), 0, false};
            const uint64_t chunk_sz = (str_info >> kStrInfoChunkShift) & kStrInfoChunkMask;
            if (str_info == 0 || chunk_sz == 0) {
                arg_w.put_cstr("(null)");
            } else {
                const bool arg_ansi = (str_info & kStrInfoIsAnsiBit) != 0;
                const size_t max_chars = (prec >= 0) ? static_cast<size_t>(prec) : ~size_t{0};
                if (!read_qword_string(base, arg_qw, end_qw, arg_ansi, arg_w, max_chars)) {
                    out.truncated = true;
                }
            }
            arg_w.finish();
            const size_t slen = arg_w.len;
            if (has_width && static_cast<size_t>(width) > slen && !flag_left) {
                out.put_repeat(' ', static_cast<size_t>(width) - slen);
            }
            out.put_bytes(arg_buf, slen);
            if (has_width && static_cast<size_t>(width) > slen && flag_left) {
                out.put_repeat(' ', static_cast<size_t>(width) - slen);
            }
            break;
        }
        case 'n': {
            // Never write memory for %n; safely consume one QWORD if present.
            uint64_t ignored = 0;
            (void)next_qw(ignored);
            break;
        }
        default: {
            // Unrecognized specifier: emit verbatim without consuming arguments.
            out.put_bytes(fmt + pct_pos, i - pct_pos);
            break;
        }
        }
    }
}

inline void decode_plain_utf16(const uint8_t* bytes, size_t size_bytes, BoundedWriter& out) noexcept {
    const size_t units = size_bytes / 2u;
    uint16_t pending_hi = 0;
    for (size_t i = 0; i < units; ++i) {
        const uint16_t cu = load_u16_le(bytes + i * 2u);
        if (cu == 0) {
            break;
        }
        if (pending_hi != 0) {
            if (cu >= 0xDC00u && cu <= 0xDFFFu) {
                const uint32_t cp = 0x10000u + ((static_cast<uint32_t>(pending_hi - 0xD800u) << 10u) | (cu - 0xDC00u));
                out.put_codepoint(cp);
                pending_hi = 0;
                continue;
            }
            out.put_codepoint(0xFFFDu);
            pending_hi = 0;
        }
        if (cu >= 0xD800u && cu <= 0xDBFFu) {
            pending_hi = cu;
        } else if (cu >= 0xDC00u && cu <= 0xDFFFu) {
            out.put_codepoint(0xFFFDu);
        } else {
            out.put_codepoint(cu);
        }
    }
    if (pending_hi != 0) {
        out.put_codepoint(0xFFFDu);
    }
}

inline void decode_plain_ansi(const uint8_t* bytes, size_t size_bytes, BoundedWriter& out) noexcept {
    size_t len = 0;
    while (len < size_bytes && bytes[len] != 0) {
        ++len;
    }
    out.put_bytes(reinterpret_cast<const char*>(bytes), len);
}

} // namespace detail

// Decodes a PIX3 v2 binary event packet (GDK WINPIX_EVENT_PIX3BLOB_V2 or Xbox InsertGpuMarker v2).
// Set `has_context_pointer = false` (default) for Xbox / Scarlett GPU markers (pixevents.h:61-65 omits
// the context QWORD under PIX_XBOX); set `true` for PC PIX CPU/context packets with ON_CONTEXT set.
inline DecodedEvent decode_pix3_v2(const void* data, size_t size_bytes, char* out_buf, size_t out_cap,
                                   bool has_context_pointer = false) noexcept {
    DecodedEvent res{};
    detail::BoundedWriter out{out_buf, out_cap, 0, false};
    if (!data || size_bytes < 8u) {
        out.finish();
        return res;
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    const size_t avail_qw = size_bytes / 8u;
    const uint64_t hdr = detail::load_u64_le(bytes);

    const uint32_t hdr_qwords = static_cast<uint32_t>(hdr & kV2SizeMask);
    const uint32_t raw_type = static_cast<uint32_t>((hdr >> kV2TypeShift) & kV2TypeMask);
    const uint8_t meta = static_cast<uint8_t>((hdr >> kV2MetaShift) & kV2MetaMask);
    res.timestamp = hdr >> kV2TimestampShift;

    if (hdr_qwords == 0u) {
        out.finish();
        return res;
    }

    switch (raw_type) {
    case 0u:
        res.type = EventType::EndEvent;
        break;
    case 1u:
        res.type = EventType::BeginEvent;
        break;
    case 2u:
        res.type = EventType::SetMarker;
        break;
    default:
        res.type = EventType::Unknown;
        out.finish();
        return res;
    }

    size_t end_qw = hdr_qwords;
    if (end_qw > avail_qw) {
        end_qw = avail_qw;
        res.truncated = true;
    }

    size_t cur_qw = 1u;
    if (res.type == EventType::EndEvent) {
        out.finish();
        res.text_len = 0;
        res.ok = true;
        return res;
    }

    if (has_context_pointer && (meta & kMetaOnContext) != 0u) {
        if (cur_qw >= end_qw) {
            res.truncated = true;
            out.finish();
            return res;
        }
        ++cur_qw;
    }

    if ((meta & kMetaColorMask) == kMetaHasColor) {
        if (cur_qw >= end_qw) {
            res.truncated = true;
            out.finish();
            return res;
        }
        res.has_explicit_color = true;
        res.color_argb = static_cast<uint32_t>(detail::load_u64_le(bytes + cur_qw * 8u));
        ++cur_qw;
    } else {
        res.has_explicit_color = false;
        res.color_index = static_cast<uint8_t>((meta >> 4u) & kMetaIndexColorMask);
    }

    if (cur_qw >= end_qw) {
        res.truncated = true;
        out.finish();
        return res;
    }

    // Read format string into stack buffer (max PIX v2 packet is 127 QWORDs = 1016 bytes).
    char fmt_buf[1024];
    detail::BoundedWriter fmt_w{fmt_buf, sizeof(fmt_buf), 0, false};
    const bool fmt_ansi = (meta & kMetaStringIsAnsi) != 0u;
    if (!detail::read_qword_string(bytes, cur_qw, end_qw, fmt_ansi, fmt_w)) {
        res.truncated = true;
    }
    fmt_w.finish();

    // If no arguments remain, emit format string verbatim unless it contains "%%".
    if (cur_qw >= end_qw) {
        out.put_bytes(fmt_buf, fmt_w.len);
    } else {
        detail::format_pix_args(fmt_buf, fmt_w.len, bytes, cur_qw, end_qw, out);
    }

    out.finish();
    res.text_len = out.len;
    res.truncated = res.truncated || out.truncated || fmt_w.truncated;
    res.ok = true;
    return res;
}

// Decodes a legacy PIX3 v1 binary blob (WINPIX_EVENT_PIX3BLOB_VERSION == 2).
// Layout: QWORD[0] = (timestamp << 20) | (v1_type << 10), optional context QWORD,
// color QWORD, PIXEncodeStringInfo QWORD, QWORD-packed format string, optional args, trailing 0ull.
inline DecodedEvent decode_pix3_v1(const void* data, size_t size_bytes, char* out_buf, size_t out_cap) noexcept {
    DecodedEvent res{};
    detail::BoundedWriter out{out_buf, out_cap, 0, false};
    if (!data || size_bytes < 8u) {
        out.finish();
        return res;
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    const size_t total_qw = size_bytes / 8u;
    const uint64_t hdr = detail::load_u64_le(bytes);
    res.timestamp = hdr >> 20u;
    const uint32_t v1_type = static_cast<uint32_t>((hdr >> 10u) & 0x3FFu);

    bool on_context = false;
    bool has_args = false;
    switch (v1_type) {
    case 1u: // PIXEvent_EndEvent
        res.type = EventType::EndEvent;
        break;
    case 16u: // PIXEvent_EndEvent_OnContext
        res.type = EventType::EndEvent;
        on_context = true;
        break;
    case 2u:  // PIXEvent_BeginEvent_VarArgs
    case 18u: // PIXEvent_BeginEvent_Formatted
        res.type = EventType::BeginEvent;
        has_args = true;
        break;
    case 3u: // PIXEvent_BeginEvent_NoArgs
        res.type = EventType::BeginEvent;
        break;
    case 4u:  // PIXEvent_SetMarker_VarArgs
    case 17u: // PIXEvent_SetMarker_Formatted
        res.type = EventType::SetMarker;
        has_args = true;
        break;
    case 5u: // PIXEvent_SetMarker_NoArgs
        res.type = EventType::SetMarker;
        break;
    case 6u: // PIXEvent_BeginEvent_OnContext_VarArgs
        res.type = EventType::BeginEvent;
        on_context = true;
        has_args = true;
        break;
    case 7u: // PIXEvent_BeginEvent_OnContext_NoArgs
        res.type = EventType::BeginEvent;
        on_context = true;
        break;
    case 8u: // PIXEvent_SetMarker_OnContext_VarArgs
        res.type = EventType::SetMarker;
        on_context = true;
        has_args = true;
        break;
    case 9u: // PIXEvent_SetMarker_OnContext_NoArgs
        res.type = EventType::SetMarker;
        on_context = true;
        break;
    default:
        out.finish();
        return res;
    }

    if (res.type == EventType::EndEvent) {
        out.finish();
        res.ok = true;
        return res;
    }

    size_t cur_qw = 1u;
    if (on_context) {
        if (cur_qw >= total_qw) {
            res.truncated = true;
            out.finish();
            return res;
        }
        ++cur_qw;
    }
    if (cur_qw + 2u > total_qw) {
        res.truncated = true;
        out.finish();
        return res;
    }

    const uint64_t color_qw = detail::load_u64_le(bytes + cur_qw * 8u);
    ++cur_qw;
    if (color_qw < 8ull) {
        res.has_explicit_color = false;
        res.color_index = static_cast<uint8_t>(color_qw);
    } else {
        res.has_explicit_color = true;
        res.color_argb = static_cast<uint32_t>(color_qw);
    }

    const uint64_t str_info = detail::load_u64_le(bytes + cur_qw * 8u);
    ++cur_qw;
    const uint64_t chunk_sz = (str_info >> kStrInfoChunkShift) & kStrInfoChunkMask;
    const bool fmt_ansi = (str_info & kStrInfoIsAnsiBit) != 0u;

    // Exclude trailing v1 sentinel QWORD (0ull) if present at the very end.
    size_t end_qw = total_qw;
    if (end_qw > cur_qw && detail::load_u64_le(bytes + (end_qw - 1u) * 8u) == 0ull) {
        --end_qw;
    }

    char fmt_buf[1024];
    detail::BoundedWriter fmt_w{fmt_buf, sizeof(fmt_buf), 0, false};
    if (str_info != 0 && chunk_sz != 0) {
        if (!detail::read_qword_string(bytes, cur_qw, end_qw, fmt_ansi, fmt_w)) {
            res.truncated = true;
        }
    }
    fmt_w.finish();

    if (has_args && cur_qw < end_qw) {
        detail::format_pix_args(fmt_buf, fmt_w.len, bytes, cur_qw, end_qw, out);
    } else {
        out.put_bytes(fmt_buf, fmt_w.len);
    }

    out.finish();
    res.text_len = out.len;
    res.truncated = res.truncated || out.truncated || fmt_w.truncated;
    res.ok = true;
    return res;
}

// Unified entry point for ID3D12GraphicsCommandList::BeginEvent / SetMarker(Metadata, pData, Size).
inline DecodedEvent decode_event(uint32_t metadata, const void* data, size_t size_bytes, char* out_buf, size_t out_cap,
                                 EventType fallback_type = EventType::SetMarker) noexcept {
    if (metadata == kMetadataPix3BlobV2) {
        return decode_pix3_v2(data, size_bytes, out_buf, out_cap, /*has_context_pointer=*/false);
    }
    if (metadata == kMetadataPix3BlobV1) {
        return decode_pix3_v1(data, size_bytes, out_buf, out_cap);
    }

    DecodedEvent res{};
    detail::BoundedWriter out{out_buf, out_cap, 0, false};
    if (!data || size_bytes == 0u) {
        out.finish();
        return res;
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    res.type = fallback_type;
    if (metadata == kMetadataPlainUnicode) {
        detail::decode_plain_utf16(bytes, size_bytes, out);
    } else {
        detail::decode_plain_ansi(bytes, size_bytes, out);
    }
    out.finish();
    res.text_len = out.len;
    res.truncated = out.truncated;
    res.ok = true;
    return res;
}

} // namespace host::gfx::pix
