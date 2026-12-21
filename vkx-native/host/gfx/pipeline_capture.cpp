#include "gfx/pipeline_capture.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "os/file.h"

#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <utility>

namespace host::gfx {

namespace {

constexpr char kMagic[8] = {'V', 'K', 'X', '6', 'P', 'C', 'A', 'P'};
constexpr uint32_t kVersion = 1;
enum : uint32_t { kProgram = 1, kRoot = 2, kPipeline = 3, kCompute = 4 };

// The sizes of what is stored as bytes: another layout is another format.
const uint32_t kLayout[] = {uint32_t(sizeof(D3D12BlendDesc)),         uint32_t(sizeof(D3D12RasterizerDesc)),
                            uint32_t(sizeof(D3D12DepthStencilDesc1)), uint32_t(sizeof(D3D12SampleDesc)),
                            uint32_t(sizeof(D3D12RtFormatArray)),     uint32_t(sizeof(VkFormat))};

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

struct Out {
    std::vector<uint8_t> b;
    template <typename T> void pod(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof v);
    }
    void bytes(const void* p, size_t n) {
        pod(uint64_t(n));
        b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
    }
};

struct In {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <typename T> T pod() {
        T v{};
        if (size_t(end - p) < sizeof v)
            return ok = false, v;
        std::memcpy(&v, p, sizeof v);
        p += sizeof v;
        return v;
    }
    CaptureSpan span() {
        const uint64_t n = pod<uint64_t>();
        if (!ok || uint64_t(end - p) < n)
            return ok = false, CaptureSpan{};
        const CaptureSpan s{p, size_t(n)};
        p += n;
        return s;
    }
    void str(std::string& out) {
        const CaptureSpan s = span();
        if (ok)
            out.assign(reinterpret_cast<const char*>(s.data), s.size);
    }
    std::vector<uint8_t> bytes() {
        const CaptureSpan s = span();
        if (!ok)
            return {};
        return std::vector<uint8_t>(s.data, s.data + s.size);
    }
};

std::vector<uint8_t> header(const std::string& tag) {
    Out o;
    o.b.assign(kMagic, kMagic + 8);
    o.pod(kVersion);
    o.pod(uint32_t(std::size(kLayout)));
    for (uint32_t s : kLayout)
        o.pod(s);
    o.bytes(tag.data(), tag.size());
    return o.b;
}

void put_pipeline(Out& o, const GraphicsPipelineDesc& d, uint64_t desc_hash, uint64_t root_hash) {
    D3D12BlendDesc blend = d.d3d_blend;
    for (auto& rt : blend.render_target)
        rt.pad[0] = rt.pad[1] = rt.pad[2] = 0;
    D3D12DepthStencilDesc1 ds = d.d3d_depth_stencil;
    ds.pad[0] = ds.pad[1] = 0;
    o.pod(desc_hash);
    o.pod(root_hash);
    for (int i = 0; i < 7; ++i) {
        const ShaderProgramRef* r = stage_refs(const_cast<GraphicsPipelineDesc&>(d), i);
        o.pod(r->present() ? r->size_bytes : uint64_t(0));
        o.pod(r->present() ? r->hash_fnv1a : uint64_t(0));
    }
    o.pod(blend);
    o.pod(d.sample_mask);
    o.pod(d.d3d_rasterizer);
    o.pod(ds);
    o.pod(d.d3d_sample_desc);
    o.pod(d.d3d_topology_type);
    o.pod(d.d3d_rt_formats);
    o.pod(d.d3d_dsv_format);
    o.pod(d.ib_strip_cut_value);
    o.pod(d.node_mask);
    o.pod(d.flags);
    o.pod(uint32_t(d.input_elements.size()));
    for (const auto& e : d.input_elements) {
        o.bytes(e.semantic_name.data(), e.semantic_name.size());
        o.pod(e.semantic_index);
        o.pod(e.dxgi_format);
        o.pod(e.vk_format);
        o.pod(e.input_slot);
        o.pod(e.aligned_byte_offset);
        o.pod(uint8_t(e.per_instance));
        o.pod(e.instance_data_step_rate);
    }
}

constexpr size_t kPipelineFixedBytes = sizeof(uint64_t) * 2 + sizeof(uint64_t) * 14 + sizeof(D3D12BlendDesc) +
                                       sizeof(uint32_t) + sizeof(D3D12RasterizerDesc) + sizeof(D3D12DepthStencilDesc1) +
                                       sizeof(D3D12SampleDesc) + sizeof(uint32_t) + sizeof(D3D12RtFormatArray) +
                                       sizeof(uint32_t) * 5;

bool get_pipeline(In& in, CapturedPipeline& c) {
    GraphicsPipelineDesc& d = c.desc;
    c.desc_hash = in.pod<uint64_t>();
    c.root_hash = in.pod<uint64_t>();
    for (int i = 0; i < 7; ++i) {
        c.program_size[i] = in.pod<uint64_t>();
        c.program_hash[i] = in.pod<uint64_t>();
    }
    d.d3d_blend = in.pod<D3D12BlendDesc>();
    d.sample_mask = in.pod<uint32_t>();
    d.d3d_rasterizer = in.pod<D3D12RasterizerDesc>();
    d.d3d_depth_stencil = in.pod<D3D12DepthStencilDesc1>();
    d.d3d_sample_desc = in.pod<D3D12SampleDesc>();
    d.d3d_topology_type = in.pod<uint32_t>();
    d.d3d_rt_formats = in.pod<D3D12RtFormatArray>();
    d.d3d_dsv_format = in.pod<uint32_t>();
    d.ib_strip_cut_value = in.pod<uint32_t>();
    d.node_mask = in.pod<uint32_t>();
    d.flags = in.pod<uint32_t>();
    const uint32_t n = in.pod<uint32_t>();
    if (!in.ok || n > 64)
        return false;
    d.input_elements.reserve(n);
    for (uint32_t i = 0; in.ok && i < n; ++i) {
        VertexInputElementDesc e;
        in.str(e.semantic_name);
        e.semantic_index = in.pod<uint32_t>();
        e.dxgi_format = in.pod<uint32_t>();
        e.vk_format = in.pod<VkFormat>();
        e.input_slot = in.pod<uint32_t>();
        e.aligned_byte_offset = in.pod<uint32_t>();
        e.per_instance = in.pod<uint8_t>() != 0;
        e.instance_data_step_rate = in.pod<uint32_t>();
        d.input_elements.push_back(std::move(e));
    }
    return in.ok;
}

bool raw_pipeline_has_nonzero_abi_padding(const uint8_t* rec, size_t size) noexcept {
    if (size < kPipelineFixedBytes)
        return false;
    constexpr size_t kBlendOff = sizeof(uint64_t) * 16;
    constexpr size_t kDsOff = kBlendOff + sizeof(D3D12BlendDesc) + sizeof(uint32_t) + sizeof(D3D12RasterizerDesc);
    D3D12BlendDesc blend{};
    std::memcpy(&blend, rec + kBlendOff, sizeof blend);
    for (const auto& rt : blend.render_target)
        if (rt.pad[0] || rt.pad[1] || rt.pad[2])
            return true;
    D3D12DepthStencilDesc1 ds{};
    std::memcpy(&ds, rec + kDsOff, sizeof ds);
    return ds.pad[0] || ds.pad[1];
}

void report_capture_failure(const char* phase, const std::string& path) {
    char quoted[512];
    DIAG(gfx_pipeline_capture_failed, "phase=%s path=%s", phase, diag::quote(quoted, sizeof quoted, path.c_str()));
}

// The game run's writer: what is already in the file is not written again.
struct Writer {
    std::mutex mu;
    bool opened = false;
    os::Fd fd = os::kNoFd;
    std::set<uint64_t> programs, roots, pipelines;

    void open(const std::string& path, const std::string& tag) {
        opened = true;
        PipelineCaptureIndex old;
        std::string why;
        if (read_pipeline_capture_index(path, tag, old, why)) {
            for (const auto& [h, _] : old.programs)
                programs.insert(h);
            for (const auto& [h, _] : old.roots)
                roots.insert(h);
            for (size_t pi = 0; pi < old.pipelines.size(); ++pi) {
                const CapturedPipelineSlice& sl = old.pipelines[pi];
                const uint8_t* rec = old.storage.data() + sl.offset;
                uint64_t dh = 0, rh = 0;
                std::memcpy(&dh, rec, 8);
                std::memcpy(&rh, rec + 8, 8);
                if (raw_pipeline_has_nonzero_abi_padding(rec, sl.size)) {
                    CapturedPipeline c;
                    if (decode_captured_pipeline(old, pi, c)) {
                        for (int i = 0; i < 7; ++i)
                            if (c.program_size[i])
                                *stage_refs(c.desc, i) = {nullptr, c.program_size[i], c.program_hash[i]};
                        map_graphics_pipeline_desc(c.desc, 0);
                        dh = hash_graphics_pipeline_desc(c.desc);
                    }
                }
                pipelines.insert(dh ^ rh * 0x9E3779B97F4A7C15ull);
            }
            for (const auto& c : old.computes)
                pipelines.insert(c.desc_hash ^ c.root_hash * 0x9E3779B97F4A7C15ull);
            const size_t torn_bytes = old.torn_bytes;
            old = {}; // unmap before opening/truncating the capture file
            bool existed = false;
            int err = 0;
            fd = os::open_file(path, os::OpenMode::write, os::OpenDisp::open_existing, existed, err);
            // a torn tail would hide every record after it: cut it off first
            if (fd != os::kNoFd) {
                os::FileMeta meta{};
                const bool cut = !torn_bytes || (os::stat_fd(fd, meta) == 0 &&
                                                 os::truncate_fd(fd, int64_t(meta.size - torn_bytes)) == 0);
                if (!cut || os::seek_fd(fd, 0, 2).value < 0) { // records append at the end
                    os::close(fd);
                    fd = os::kNoFd;
                }
            }
        } else {
            fd = os::open_write_truncate(path.c_str());
            if (fd != os::kNoFd) {
                const std::vector<uint8_t> h = header(tag);
                if (!os::write_all(fd, h.data(), h.size())) {
                    os::close(fd);
                    fd = os::kNoFd;
                }
            }
        }
        if (fd == os::kNoFd)
            report_capture_failure("open", path);
    }
    void record(uint32_t kind, const Out& o) {
        std::vector<uint8_t> r(8);
        const uint32_t n = uint32_t(o.b.size());
        std::memcpy(r.data(), &kind, 4);
        std::memcpy(r.data() + 4, &n, 4);
        r.insert(r.end(), o.b.begin(), o.b.end());
        if (fd != os::kNoFd && !os::write_all(fd, r.data(), r.size())) {
            report_capture_failure("append", runtime_config().pipeline_capture_path);
            os::close(fd);
            fd = os::kNoFd;
        }
    }
};

Writer& writer() {
    static Writer w;
    return w;
}

} // namespace

ShaderProgramRef* stage_refs(GraphicsPipelineDesc& d, int i) {
    ShaderProgramRef* r[7] = {&d.vs, &d.ps, &d.ds, &d.hs, &d.gs, &d.as, &d.ms};
    return r[i];
}

uint64_t hash_root_signature_blob(const uint8_t* data, size_t size) noexcept {
    return fnv1a(data, size);
}

void capture_graphics_pipeline(const GraphicsPipelineDesc& desc, const std::vector<uint8_t>& root_blob,
                               uint64_t precomputed_desc_hash, uint64_t precomputed_root_hash) {
    const GfxRuntimeConfig& cfg = runtime_config();
    if (cfg.pipeline_capture_path.empty())
        return;
    const uint64_t desc_hash = precomputed_desc_hash ? precomputed_desc_hash : hash_graphics_pipeline_desc(desc);
    const uint64_t root_hash =
        precomputed_root_hash ? precomputed_root_hash : fnv1a(root_blob.data(), root_blob.size());
    Writer& w = writer();
    std::lock_guard lk(w.mu);
    if (!w.opened)
        w.open(cfg.pipeline_capture_path, cfg.pipeline_capture_tag);
    if (w.fd == os::kNoFd || !w.pipelines.insert(desc_hash ^ root_hash * 0x9E3779B97F4A7C15ull).second)
        return;
    for (int i = 0; i < 7; ++i) {
        const ShaderProgramRef* r = stage_refs(const_cast<GraphicsPipelineDesc&>(desc), i);
        if (r->present() && w.programs.insert(r->hash_fnv1a).second) {
            Out o;
            o.pod(r->hash_fnv1a);
            o.bytes(r->guest_ptr, r->size_bytes);
            w.record(kProgram, o);
        }
    }
    if (w.roots.insert(root_hash).second) {
        Out o;
        o.pod(root_hash);
        o.bytes(root_blob.data(), root_blob.size());
        w.record(kRoot, o);
    }
    Out o;
    put_pipeline(o, desc, desc_hash, root_hash);
    w.record(kPipeline, o);
}

void capture_compute_pipeline(const ComputePipelineDesc& desc, const std::vector<uint8_t>& root_blob,
                              uint64_t precomputed_root_hash) {
    const GfxRuntimeConfig& cfg = runtime_config();
    if (cfg.pipeline_capture_path.empty() || !desc.cs.present())
        return;
    const uint64_t desc_hash = hash_compute_pipeline_desc(desc);
    const uint64_t root_hash =
        precomputed_root_hash ? precomputed_root_hash : fnv1a(root_blob.data(), root_blob.size());
    Writer& w = writer();
    std::lock_guard lk(w.mu);
    if (!w.opened)
        w.open(cfg.pipeline_capture_path, cfg.pipeline_capture_tag);
    if (w.fd == os::kNoFd || !w.pipelines.insert(desc_hash ^ root_hash * 0x9E3779B97F4A7C15ull).second)
        return;
    if (w.programs.insert(desc.cs.hash_fnv1a).second) {
        Out o;
        o.pod(desc.cs.hash_fnv1a);
        o.bytes(desc.cs.guest_ptr, desc.cs.size_bytes);
        w.record(kProgram, o);
    }
    if (w.roots.insert(root_hash).second) {
        Out o;
        o.pod(root_hash);
        o.bytes(root_blob.data(), root_blob.size());
        w.record(kRoot, o);
    }
    Out o;
    o.pod(desc_hash);
    o.pod(root_hash);
    o.pod(desc.cs.size_bytes);
    o.pod(desc.cs.hash_fnv1a);
    o.pod(desc.node_mask);
    o.pod(desc.flags);
    w.record(kCompute, o);
}

void CaptureStorage::reset() noexcept {
    mapped_.reset();
    owned_.clear();
}

void CaptureStorage::assign_owned(std::vector<uint8_t>&& buf) noexcept {
    reset();
    owned_ = std::move(buf);
}

void CaptureStorage::assign_mapped(os::MappedFile&& mapped) noexcept {
    reset();
    mapped_ = std::move(mapped);
}

bool read_pipeline_capture_index(const std::string& path, const std::string& tag, PipelineCaptureIndex& out,
                                 std::string& why) {
    out = {};
    const os::Fd fd = os::open_read(path);
    if (fd == os::kNoFd)
        return why = "no capture (" + path + "): a game run makes one", false;
    const int64_t sz = os::file_size(fd);
    if (sz < 0) {
        os::close(fd);
        return why = "cannot read " + path, false;
    }
    bool mapped = false;
    if (sz > 0) {
        os::MappedFile mf(path);
        if (mf.data()) {
            out.storage.assign_mapped(std::move(mf));
            mapped = true;
        }
    }
    if (!mapped && sz > 0) {
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        const bool read_ok = os::read_at(fd, buf.data(), buf.size(), 0);
        if (!read_ok) {
            os::close(fd);
            return why = "cannot read " + path, false;
        }
        out.storage.assign_owned(std::move(buf));
    }
    os::close(fd);
    const uint8_t* const f_data = out.storage.data();
    const size_t f_size = out.storage.size();
    In in{f_data, f_data + f_size};
    const std::vector<uint8_t> want = header(tag);
    const std::vector<uint8_t> mine(want.begin(), want.end() - long(tag.size()) - 8);
    if (f_size < mine.size() || std::memcmp(f_data, mine.data(), mine.size()) != 0)
        return why = "the capture is of another format or layout", false;
    in.p += mine.size();
    const CaptureSpan t = in.span();
    out.tag.assign(reinterpret_cast<const char*>(t.data), t.size);
    if (!in.ok || out.tag != tag)
        return why = "the capture was made for another executable (" + out.tag + ")", false;
    if (f_size > 1024 * 1024)
        out.pipelines.reserve(f_size / 900);
    while (in.ok && in.p < in.end) {
        const uint8_t* rec = in.p;
        const uint32_t kind = in.pod<uint32_t>(), n = in.pod<uint32_t>();
        if (!in.ok || uint64_t(in.end - in.p) < n) {
            out.torn_bytes = size_t(in.end - rec);
            break;
        }
        const uint8_t* payload = in.p;
        in.p += n;
        if (kind == kProgram || kind == kRoot) {
            In r{payload, payload + n};
            const uint64_t h = r.pod<uint64_t>();
            const CaptureSpan b = r.span();
            if (r.ok)
                (kind == kProgram ? out.programs : out.roots)[h] = b;
        } else if (kind == kPipeline) {
            if (n >= kPipelineFixedBytes) {
                uint64_t mx = 0;
                for (int s = 0; s < 7; ++s) {
                    uint64_t ps = 0;
                    std::memcpy(&ps, payload + 16 + size_t(s) * 16, 8);
                    if (ps > mx)
                        mx = ps;
                }
                const uint32_t mx32 = mx > UINT32_MAX ? UINT32_MAX : uint32_t(mx);
                out.pipelines.push_back({size_t(payload - f_data), n, mx32});
            }
        } else if (kind == kCompute) {
            In r{payload, payload + n};
            CapturedCompute c;
            c.desc_hash = r.pod<uint64_t>();
            c.root_hash = r.pod<uint64_t>();
            c.program_size = r.pod<uint64_t>();
            c.program_hash = r.pod<uint64_t>();
            c.desc.node_mask = r.pod<uint32_t>();
            c.desc.flags = r.pod<uint32_t>();
            if (r.ok)
                out.computes.push_back(c);
        }
    }
    return true;
}

bool peek_captured_pipeline_header(const PipelineCaptureIndex& idx, size_t i, CapturedPipelineHeader& out) noexcept {
    if (i >= idx.pipelines.size())
        return false;
    const CapturedPipelineSlice& sl = idx.pipelines[i];
    if (sl.size < kPipelineFixedBytes || sl.offset + sl.size > idx.storage.size())
        return false;
    const uint8_t* p = idx.storage.data() + sl.offset;
    std::memcpy(&out.desc_hash, p, 8);
    std::memcpy(&out.root_hash, p + 8, 8);
    for (int s = 0; s < 7; ++s) {
        std::memcpy(&out.program_size[s], p + 16 + size_t(s) * 16, 8);
        std::memcpy(&out.program_hash[s], p + 24 + size_t(s) * 16, 8);
    }
    constexpr size_t kBlendOff = 128;
    constexpr size_t kRt0Off = kBlendOff + offsetof(D3D12BlendDesc, render_target);
    constexpr size_t kRastOff = kBlendOff + sizeof(D3D12BlendDesc) + sizeof(uint32_t);
    constexpr size_t kSampleOff = kRastOff + sizeof(D3D12RasterizerDesc) + sizeof(D3D12DepthStencilDesc1);
    constexpr size_t kTopoOff = kSampleOff + sizeof(D3D12SampleDesc);
    constexpr size_t kRtFmtOff = kTopoOff + sizeof(uint32_t);
    std::memcpy(&out.rt0_blend, p + kRt0Off, sizeof out.rt0_blend);
    std::memcpy(&out.rasterizer, p + kRastOff, sizeof out.rasterizer);
    std::memcpy(&out.sample_desc, p + kSampleOff, sizeof out.sample_desc);
    std::memcpy(&out.topology_type, p + kTopoOff, sizeof out.topology_type);
    std::memcpy(&out.rt_formats, p + kRtFmtOff, sizeof out.rt_formats);
    return true;
}

bool decode_captured_pipeline(const PipelineCaptureIndex& idx, size_t i, CapturedPipeline& out) {
    if (i >= idx.pipelines.size())
        return false;
    const CapturedPipelineSlice& sl = idx.pipelines[i];
    if (sl.offset + sl.size > idx.storage.size())
        return false;
    out = {};
    In r{idx.storage.data() + sl.offset, idx.storage.data() + sl.offset + sl.size};
    return get_pipeline(r, out);
}

bool read_pipeline_capture(const std::string& path, const std::string& tag, PipelineCapture& out, std::string& why) {
    PipelineCaptureIndex idx;
    if (!read_pipeline_capture_index(path, tag, idx, why))
        return false;
    out.tag = std::move(idx.tag);
    out.torn_bytes = idx.torn_bytes;
    out.computes = std::move(idx.computes);
    for (const auto& [h, sp] : idx.programs)
        out.programs[h].assign(sp.data, sp.data + sp.size);
    for (const auto& [h, sp] : idx.roots)
        out.roots[h].assign(sp.data, sp.data + sp.size);
    out.pipelines.reserve(idx.pipelines.size());
    for (size_t i = 0; i < idx.pipelines.size(); ++i) {
        CapturedPipeline c;
        if (decode_captured_pipeline(idx, i, c))
            out.pipelines.push_back(std::move(c));
    }
    return true;
}

} // namespace host::gfx
