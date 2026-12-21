#include "loader/pe_image.h"
#include "diag/diag.h"
#include "loader/pe_format.h"
#include "os/file.h"
#include "os/thread.h"
#include "os/vm.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace host {

namespace {

uint64_t round_vm_granularity(uint64_t bytes) {
    return (bytes + os::kVmGranularity - 1) & ~(os::kVmGranularity - 1);
}

os::Access access_from_pe_characteristics(uint32_t ch) {
    const bool r = (ch & pe::kSecRead) != 0;
    const bool w = (ch & pe::kSecWrite) != 0;
    const bool x = (ch & pe::kSecExec) != 0;
    if (w && x)
        return os::Access::read_write_execute;
    if (x)
        return os::Access::read_execute;
    if (w)
        return os::Access::read_write;
    if (r)
        return os::Access::read;
    return os::Access::none;
}

std::string vm_failure(const char* op, os::VmResult r) {
    return std::string(op) + " failed (" + os::to_string(r) + ", error " + std::to_string(os::vm_error()) + ")";
}

// The PE file, open for reading. Only the headers are read into memory here; section bytes are read straight into
// the mapped image with os::read_at (one copy from the page cache, no file-sized buffer to fault in and copy again).
// Images cannot be file-mapped directly: every package image except XCurl has 0x200 file alignment, so section file
// offsets are not page-congruent with their RVAs.
struct PeFile {
    os::Fd fd = os::kNoFd;
    uint64_t size = 0;
    std::vector<uint8_t> head; // the first bytes of the file (at least the headers once validated)
    std::string name;

    explicit PeFile(const std::filesystem::path& path) : name(path.filename().string()) {
        fd = os::open_read(path);
        if (fd == os::kNoFd)
            throw std::runtime_error("cannot open PE file: " + path.string());
        const int64_t sz = os::file_size(fd);
        if (sz <= 0) {
            os::close(fd);
            fd = os::kNoFd;
            throw std::runtime_error("empty or unreadable PE file: " + path.string());
        }
        size = static_cast<uint64_t>(sz);
        ensure_head(std::min<uint64_t>(size, 64 * 1024));
    }
    ~PeFile() {
        if (fd != os::kNoFd)
            os::close(fd);
    }
    PeFile(const PeFile&) = delete;
    PeFile& operator=(const PeFile&) = delete;

    void read_at(void* dst, uint64_t len, uint64_t off) const {
        if (!os::read_at(fd, dst, static_cast<size_t>(len), off))
            throw std::runtime_error(name + ": short read");
    }
    // Makes the first `n` bytes (n <= size) available in `head`.
    void ensure_head(uint64_t n) {
        if (head.size() >= n)
            return;
        const size_t have = head.size();
        head.resize(static_cast<size_t>(n));
        read_at(head.data() + have, n - have, have);
    }
};

template <typename T> T* rva_ptr(uint8_t* base, uint32_t rva) {
    return reinterpret_cast<T*>(base + rva);
}

void check_bounds(const std::string& img, uint64_t rva, uint64_t len, uint32_t image_size, const char* label) {
    if (rva > image_size || len > image_size - rva) {
        throw std::runtime_error(img + ": " + label + " exceeds SizeOfImage");
    }
}

std::string read_bounded_cstr(const std::string& img, uint8_t* base, uint32_t image_size, uint32_t rva,
                              const char* label) {
    if (rva >= image_size) {
        throw std::runtime_error(img + ": " + label + " RVA out of bounds");
    }
    const char* p = reinterpret_cast<const char*>(base + rva);
    const void* nul = std::memchr(p, 0, image_size - rva);
    if (!nul) {
        throw std::runtime_error(img + ": " + label + " is not null-terminated within image");
    }
    return std::string(p, static_cast<const char*>(nul) - p);
}

pe::DataDir data_dir_at(const pe::PeHeaders64* hdr, unsigned index) {
    return index < hdr->opt.num_data_dirs ? hdr->opt.data_dirs[index] : pe::DataDir{};
}

uint64_t image_va_to_rva(const PeImage& img, uint64_t va, const char* label) {
    const uint64_t base = reinterpret_cast<uint64_t>(img.base);
    if (va < base || va - base >= img.image_size) {
        throw std::runtime_error(img.name + ": " + label + " VA lies outside mapped image");
    }
    return va - base;
}

const pe::SectionHeader* section_table(const pe::PeHeaders64* hdr) {
    const uint8_t* opt_bytes = reinterpret_cast<const uint8_t*>(&hdr->opt);
    return reinterpret_cast<const pe::SectionHeader*>(opt_bytes + hdr->coff.opt_header_size);
}

bool parse_ordinal_string(const std::string& sym, uint16_t& out_ord) {
    if (sym.size() < 2 || sym[0] != '#')
        return false;
    uint32_t val = 0;
    for (size_t i = 1; i < sym.size(); ++i) {
        if (sym[i] < '0' || sym[i] > '9')
            return false;
        val = val * 10u + static_cast<uint32_t>(sym[i] - '0');
        if (val > 0xFFFFu)
            return false;
    }
    out_ord = static_cast<uint16_t>(val);
    return true;
}

} // namespace

PeLoader::PeLoader(ImportRegistry& registry, PeLoaderConfig config) : registry_(registry), config_(std::move(config)) {
    stubs_.set_resolver([this](uint64_t rip) -> std::string {
        std::string mod;
        uint32_t rva = 0;
        if (locate_address(rip, mod, rva)) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "0x%016llx (%s+0x%x)", static_cast<unsigned long long>(rip), mod.c_str(),
                          rva);
            return buf;
        }
        return {};
    });
}

PeLoader::~PeLoader() {
    std::lock_guard lk(loader_lock());
    size_t undelivered = 0;
    for (PeImage* img : attach_order_)
        if (img->state == ModuleState::Active)
            ++undelivered;
    if (undelivered != 0) {
        if (GuestThread::current() != nullptr) {
            try {
                process_detach(/*process_terminating=*/true);
            } catch (const std::exception& e) {
                char q[256];
                DIAG(loader_detach_anomaly, "why=exception text=%s", diag::quote(q, sizeof q, e.what()));
            }
        } else {
            DIAG(loader_detach_anomaly, "why=outside_gate undelivered=%zu", undelivered);
        }
    }

    publish_spans({});

    for (auto& img : modules_) {
        if (img->state == ModuleState::Failed) {
            if (img->base) {
                if (img->uses_window)
                    os::release_window(reinterpret_cast<uint64_t>(img->base));
                else
                    os::unmap(img->base, img->mapped_size); // the reservation rollback left
            }
            continue;
        }
        if (img->unwind_table) {
            os::unregister_unwind_table(img->unwind_table);
            img->unwind_table = nullptr;
        }
        if (img->module_id != kInvalidModule)
            ModuleList::global().remove(img->module_id, /*drop_attached=*/true);
        if (img->base) {
            if (img->uses_window)
                os::release_window(reinterpret_cast<uint64_t>(img->base));
            else
                os::unmap(img->base, img->mapped_size);
        }
    }
    modules_.clear();
    by_lower_name_.clear();
    activation_order_.clear();
    attach_order_.clear();
}

PeImage& PeLoader::load_main(const std::filesystem::path& exe_path) {
    std::lock_guard lk(loader_lock());
    if (main_loaded_) {
        throw std::runtime_error("main PE executable already loaded");
    }
    return load_file(exe_path, /*is_main=*/true);
}

PeImage& PeLoader::load_dll(const std::filesystem::path& dll_path) {
    std::lock_guard lk(loader_lock());
    return load_file(dll_path, /*is_main=*/false);
}

// One load is a transaction: the module and every dependency it maps become Bound together, or are all rolled back.
PeImage& PeLoader::load_file(const std::filesystem::path& path, bool is_main) {
    const std::string lower_name = ascii_lower(path.filename().string());
    if (PeImage* existing = find_any(lower_name)) {
        return *existing;
    }

    const bool outermost = txn_depth_ == 0;
    if (outermost)
        txn_images_.clear();
    ++txn_depth_;
    PeImage* img = nullptr;
    try {
        img = &map_and_parse(path, is_main);
        if (is_main) {
            main_loaded_ = true;
            main_image_ = img;
        }

        const auto* dos = reinterpret_cast<const pe::DosHeader*>(img->base);
        const auto* hdr = rva_ptr<pe::PeHeaders64>(img->base, static_cast<uint32_t>(dos->pe_offset));
        bind_all_imports(*img, hdr);
        apply_section_protections(*img, hdr);
        activation_order_.push_back(img);
    } catch (...) {
        --txn_depth_;
        if (outermost) {
            for (auto it = txn_images_.rbegin(); it != txn_images_.rend(); ++it)
                rollback(**it);
            txn_images_.clear();
        }
        throw;
    }
    --txn_depth_;
    if (outermost) {
        // Commit: publish the new modules' address spans and make them visible.
        const SpanSnapshot* cur = spans_snap_.load(std::memory_order_seq_cst);
        std::vector<AddrSpan> next = cur ? cur->spans : std::vector<AddrSpan>{};
        for (PeImage* m : txn_images_) {
            uint32_t unwind_status = 0;
            m->unwind_table = os::register_unwind_table(m->base, m->image_size, m->runtime_functions,
                                                        m->runtime_function_count, m->name.c_str(), &unwind_status);
            if (unwind_status != 0) {
                DIAG_STOP(seh_unwind_register_failed, 134, "mod=%s base=%p entries=%u status=%#x", m->name.c_str(),
                          static_cast<void*>(m->base), m->runtime_function_count, unwind_status);
            }
            m->state = ModuleState::Bound;
            next.push_back({reinterpret_cast<uint64_t>(m->base), m->image_size, m->name.c_str(), m->runtime_functions,
                            m->runtime_function_count});
        }
        publish_spans(std::move(next));
        txn_images_.clear();
    }
    return *img;
}

void PeLoader::rollback(PeImage& img) {
    if (img.state == ModuleState::Failed)
        return;
    if (img.unwind_table) {
        os::unregister_unwind_table(img.unwind_table);
        img.unwind_table = nullptr;
    }
    if (img.module_id != kInvalidModule) {
        ModuleList::global().remove(img.module_id, /*drop_attached=*/true);
        img.module_id = kInvalidModule;
    }
    if (const SpanSnapshot* cur = spans_snap_.load(std::memory_order_seq_cst)) {
        const uint64_t b = reinterpret_cast<uint64_t>(img.base);
        std::vector<AddrSpan> next;
        for (const AddrSpan& sp : cur->spans)
            if (sp.base != b)
                next.push_back(sp);
        if (next.size() != cur->spans.size())
            publish_spans(std::move(next)); // returns once no reader can still see the span: unmapping is safe
    }
    if (auto it = by_lower_name_.find(img.lower_name); it != by_lower_name_.end() && it->second == &img)
        by_lower_name_.erase(it);
    // The range stays reserved, read-only and zero-filled until the loader is destroyed: a diagnostic that looked
    // up an address in this image a moment ago may still read the record it got (it now reads zeros), and the
    // address is not reused for another image meanwhile.
    if (img.base) {
        const uint64_t base_addr = reinterpret_cast<uint64_t>(img.base);
        if (img.uses_window) {
            if (os::commit(base_addr, img.mapped_size, os::Access::read) != os::VmResult::ok) {
                os::release_window(base_addr);
                img.base = nullptr;
            }
        } else {
            if (os::protect(base_addr, img.mapped_size, os::Access::read_write) == os::VmResult::ok) {
                std::memset(img.base, 0, img.mapped_size);
                os::protect(base_addr, img.mapped_size, os::Access::read);
            } else {
                os::unmap(img.base, img.mapped_size);
                img.base = nullptr;
            }
        }
    }
    if (img.is_main) {
        main_loaded_ = false;
        main_image_ = nullptr;
    }
    img.state = ModuleState::Failed;
    img.activated = false;
    img.runtime_functions = nullptr;
    img.runtime_function_count = 0;
    img.exports_by_name.clear();
    img.exports_by_ordinal.clear();
    img.forwarders_by_name.clear();
    img.forwarders_by_ordinal.clear();
}

PeImage& PeLoader::map_and_parse(const std::filesystem::path& path, bool is_main) {
    PeFile file(path);
    const std::string name = path.filename().string();
    const std::string key = ascii_lower(name);

    if (file.size < sizeof(pe::DosHeader)) {
        throw std::runtime_error(name + ": truncated DOS header");
    }
    const auto* dos = reinterpret_cast<const pe::DosHeader*>(file.head.data());
    if (dos->magic != pe::kDosMagic) {
        throw std::runtime_error(name + ": invalid DOS magic");
    }
    if (dos->pe_offset < 0 || static_cast<uint64_t>(dos->pe_offset) + sizeof(pe::PeHeaders64) > file.size) {
        throw std::runtime_error(name + ": PE headers out of file bounds");
    }
    const int32_t pe_offset = dos->pe_offset;
    file.ensure_head(static_cast<uint64_t>(pe_offset) + sizeof(pe::PeHeaders64));
    dos = reinterpret_cast<const pe::DosHeader*>(file.head.data());
    const auto* hdr = reinterpret_cast<const pe::PeHeaders64*>(file.head.data() + pe_offset);
    if (hdr->signature != pe::kPeSignature || hdr->coff.machine != pe::kMachineX64) {
        throw std::runtime_error(name + ": not an x86-64 PE binary");
    }
    if (hdr->coff.opt_header_size < sizeof(pe::OptionalHeader64) || hdr->opt.magic != pe::kPe32PlusMagic) {
        throw std::runtime_error(name + ": not a PE32+ image");
    }

    const uint64_t sec_table_end = static_cast<uint64_t>(dos->pe_offset) + 4u + sizeof(pe::CoffHeader) +
                                   hdr->coff.opt_header_size +
                                   static_cast<uint64_t>(hdr->coff.num_sections) * sizeof(pe::SectionHeader);
    if (sec_table_end > file.size) {
        throw std::runtime_error(name + ": section table exceeds file size");
    }
    if (hdr->opt.image_size == 0 || hdr->opt.headers_size < sec_table_end ||
        hdr->opt.headers_size > hdr->opt.image_size || hdr->opt.headers_size > file.size) {
        throw std::runtime_error(name + ": invalid header/image sizes");
    }
    file.ensure_head(std::max<uint64_t>(sec_table_end, hdr->opt.headers_size));
    dos = reinterpret_cast<const pe::DosHeader*>(file.head.data());
    hdr = reinterpret_cast<const pe::PeHeaders64*>(file.head.data() + pe_offset);
    if (hdr->opt.entry_rva != 0 && hdr->opt.entry_rva >= hdr->opt.image_size) {
        throw std::runtime_error(name + ": entry RVA exceeds SizeOfImage");
    }

    auto img_ptr = std::make_unique<PeImage>();
    PeImage* img = img_ptr.get();
    img->name = name;
    img->lower_name = key;
    img->path = path;
    img->preferred_base = hdr->opt.image_base;
    img->image_size = hdr->opt.image_size;
    img->entry_rva = hdr->opt.entry_rva;
    img->is_dll = (hdr->coff.characteristics & pe::kCharDll) != 0;
    img->is_main = is_main;

    // Reserve and map image memory:
    // Main image requests its preferred ImageBase via os::claim_window (adopting the launcher's placeholder on
    // Windows, or MAP_FIXED_NOREPLACE on Linux) unless force_relocate_main is set; further modules map wherever
    // they fit (preferred base if non-relocatable, else OS-chosen).
    const uint64_t map_size = round_vm_granularity(hdr->opt.image_size);
    void* base_mem = nullptr;
    bool uses_window = false;
    const auto reloc_dir = data_dir_at(hdr, pe::kDataDirBaseReloc);

    auto try_window = [&](uint64_t addr) -> void* {
        if (os::claim_window(addr, map_size) != os::VmResult::ok)
            return nullptr;
        if (os::commit(addr, map_size, os::Access::read_write) != os::VmResult::ok) {
            os::release_window(addr);
            return nullptr;
        }
        uses_window = true;
        return reinterpret_cast<void*>(addr);
    };

    if (is_main && config_.force_relocate_main) {
        const uint64_t alt_base = hdr->opt.image_base + 0x10000000ULL;
        base_mem = try_window(alt_base);
        if (!base_mem || reinterpret_cast<uint64_t>(base_mem) == hdr->opt.image_base) {
            if (base_mem) {
                os::release_window(reinterpret_cast<uint64_t>(base_mem));
                base_mem = nullptr;
                uses_window = false;
            }
            base_mem = os::map_zeroed(map_size);
            if (base_mem && reinterpret_cast<uint64_t>(base_mem) == hdr->opt.image_base) {
                void* second = os::map_zeroed(map_size);
                os::unmap(base_mem, map_size);
                base_mem = second;
            }
        }
    } else if (is_main) {
        base_mem = try_window(hdr->opt.image_base);
        if (!base_mem) {
            if (reloc_dir.size == 0) {
                throw std::runtime_error(name + ": preferred base taken and image has no relocations");
            }
            base_mem = os::map_zeroed(map_size);
        }
    } else {
        // Secondary DLL: let the OS place it freely (relocated cleanly via .reloc),
        // or try preferred base if it has no relocation directory.
        if (reloc_dir.size == 0) {
            base_mem = try_window(hdr->opt.image_base);
        } else {
            base_mem = os::map_zeroed(map_size);
        }
    }
    if (!base_mem) {
        throw std::runtime_error(name + ": virtual memory allocation failed (error " + std::to_string(os::vm_error()) +
                                 ")");
    }

    img->base = static_cast<uint8_t*>(base_mem);
    img->mapped_size = map_size;
    img->uses_window = uses_window;
    modules_.push_back(std::move(img_ptr));
    by_lower_name_[key] = img;
    txn_images_.push_back(img);

    // Copy headers and section payloads (MAP_ANONYMOUS supplies zero-filled virtual tails / BSS).
    // No MADV_HUGEPAGE: with this machine's THP defrag policy ("madvise") the kernel then compacts memory
    // synchronously, which measured 48-102 ms for the executable when free memory was fragmented, against 22-25 ms
    // with 4 KiB pages faulted inside pread. Pages never touched, such as most of .data's zero fill, stay unallocated.
    std::memcpy(img->base, file.head.data(), hdr->opt.headers_size);
    const pe::SectionHeader* secs = section_table(hdr);
    img->sections.reserve(hdr->coff.num_sections);
    for (uint16_t i = 0; i < hdr->coff.num_sections; ++i) {
        const pe::SectionHeader& s = secs[i];
        if (s.virtual_address < hdr->opt.headers_size) {
            throw std::runtime_error(name + ": section " + std::to_string(i) + " overlaps headers");
        }
        size_t nlen = 0;
        while (nlen < 8 && s.name[nlen] != '\0')
            ++nlen;
        img->sections.push_back({
            std::string(s.name, nlen),
            s.virtual_address,
            s.virtual_size,
            s.raw_size,
            s.characteristics,
        });

        const uint32_t to_copy = std::min(s.raw_size, s.virtual_size ? s.virtual_size : s.raw_size);
        if (to_copy == 0)
            continue;
        if (s.raw_offset > file.size || to_copy > file.size - s.raw_offset) {
            throw std::runtime_error(name + ": section " + std::to_string(i) + " exceeds file size");
        }
        check_bounds(name, s.virtual_address, to_copy, img->image_size, "section payload");
        file.read_at(img->base + s.virtual_address, to_copy, s.raw_offset);
    }

    const auto* mapped_hdr = rva_ptr<pe::PeHeaders64>(img->base, static_cast<uint32_t>(dos->pe_offset));
    apply_base_relocations(*img, mapped_hdr);
    ModuleDesc desc;
    setup_tls_descriptor(*img, mapped_hdr, desc);
    setup_exception_directory(*img, mapped_hdr);
    parse_export_directory(*img, mapped_hdr);

    // Register with the thread gate: its static TLS slot (installed on every live thread now) and its entry point
    // for thread notifications once it is initialised.
    desc.name = img->name;
    desc.base = img->base;
    desc.dll_entry = (img->is_dll && img->entry_rva != 0) ? img->base + img->entry_rva : nullptr;
    desc.image_size = img->image_size;
    img->module_id = ModuleList::global().add(desc);
    if (img->tls.present) {
        img->tls.slot = ModuleList::global().tls_slot(img->module_id);
        if (img->tls.index_va != 0) {
            // The directory's fields were relocated with the image: index_va is a mapped address (checked above).
            const uint64_t idx_rva = img->tls.index_va - reinterpret_cast<uint64_t>(img->base);
            *rva_ptr<uint32_t>(img->base, static_cast<uint32_t>(idx_rva)) = img->tls.slot;
        }
    }
    return *img;
}

void PeLoader::apply_base_relocations(PeImage& img, const void* pe_hdr) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);
    const int64_t delta =
        static_cast<int64_t>(reinterpret_cast<uint64_t>(img.base)) - static_cast<int64_t>(img.preferred_base);
    if (delta == 0)
        return;

    img.relocated = true;
    const auto dir = data_dir_at(hdr, pe::kDataDirBaseReloc);
    if (dir.size == 0 || dir.rva == 0) {
        throw std::runtime_error(img.name + ": relocated image lacks base relocation table");
    }
    check_bounds(img.name, dir.rva, dir.size, img.image_size, "base relocation table");

    uint8_t* p = img.base + dir.rva;
    uint8_t* end = p + dir.size;
    while (p < end) {
        const size_t avail = static_cast<size_t>(end - p);
        const auto* blk = reinterpret_cast<const pe::RelocBlock*>(p);
        if (avail < sizeof(pe::RelocBlock) || blk->block_size < sizeof(pe::RelocBlock) || blk->block_size > avail) {
            throw std::runtime_error(img.name + ": malformed relocation block");
        }
        const size_t n = (blk->block_size - sizeof(pe::RelocBlock)) / sizeof(uint16_t);
        const auto* items = reinterpret_cast<const uint16_t*>(p + sizeof(pe::RelocBlock));
        for (size_t i = 0; i < n; ++i) {
            const uint16_t kind = items[i] >> 12;
            const uint16_t off = items[i] & 0x0FFFu;
            if (kind == pe::kRelocAbsolute)
                continue;

            const uint64_t rva = static_cast<uint64_t>(blk->page_rva) + off;
            if (rva < hdr->opt.headers_size) {
                throw std::runtime_error(img.name + ": relocation lands inside PE headers");
            }
            if (kind == pe::kRelocDir64) {
                check_bounds(img.name, rva, sizeof(uint64_t), img.image_size, "DIR64 fixup");
                auto* slot = rva_ptr<uint64_t>(img.base, static_cast<uint32_t>(rva));
                *slot = static_cast<uint64_t>(static_cast<int64_t>(*slot) + delta);
                img.reloc_count++;
            } else if (kind == pe::kRelocHighLow) {
                check_bounds(img.name, rva, sizeof(uint32_t), img.image_size, "HIGHLOW fixup");
                auto* slot = rva_ptr<uint32_t>(img.base, static_cast<uint32_t>(rva));
                const int64_t updated = static_cast<int64_t>(*slot) + delta;
                if (updated < 0 || updated > 0xFFFFFFFFLL) {
                    throw std::runtime_error(img.name + ": HIGHLOW fixup out of 32-bit range");
                }
                *slot = static_cast<uint32_t>(updated);
                img.reloc_count++;
            } else {
                throw std::runtime_error(img.name + ": unsupported relocation kind " + std::to_string(kind));
            }
        }
        p += blk->block_size;
    }
}

void PeLoader::setup_tls_descriptor(PeImage& img, const void* pe_hdr, ModuleDesc& desc) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);
    const auto dir = data_dir_at(hdr, pe::kDataDirTls);
    if (dir.size == 0 || dir.rva == 0)
        return;
    check_bounds(img.name, dir.rva, sizeof(pe::TlsDir64), img.image_size, "TLS directory");

    const auto* tls = rva_ptr<pe::TlsDir64>(img.base, dir.rva);
    if (!tls->raw_start_va && !tls->raw_end_va && !tls->index_va && !tls->callbacks_va && !tls->zero_fill_size) {
        return;
    }
    if (tls->raw_end_va < tls->raw_start_va) {
        throw std::runtime_error(img.name + ": TLS raw_end_va < raw_start_va");
    }

    const uint64_t raw_bytes = tls->raw_end_va - tls->raw_start_va;
    if (raw_bytes + tls->zero_fill_size > 0xFFFFFFFFULL) {
        throw std::runtime_error(img.name + ": TLS template size overflow");
    }

    const uint8_t* tmpl_ptr = nullptr;
    if (raw_bytes > 0) {
        const uint64_t rva = image_va_to_rva(img, tls->raw_start_va, "TLS template");
        check_bounds(img.name, rva, raw_bytes, img.image_size, "TLS template");
        tmpl_ptr = img.base + rva;
    }

    uint64_t idx_rva = 0;
    if (tls->index_va != 0) {
        idx_rva = image_va_to_rva(img, tls->index_va, "TLS index");
        check_bounds(img.name, idx_rva, sizeof(uint32_t), img.image_size, "TLS index");
    }

    std::vector<TlsCallbackRaw> raw_cbs;
    std::vector<uint64_t> cb_vas;
    if (tls->callbacks_va != 0) {
        const uint64_t table_rva = image_va_to_rva(img, tls->callbacks_va, "TLS callbacks");
        for (uint64_t i = 0;; ++i) {
            const uint64_t entry_rva = table_rva + i * sizeof(uint64_t);
            check_bounds(img.name, entry_rva, sizeof(uint64_t), img.image_size, "TLS callback slot");
            const uint64_t fn_va = *rva_ptr<uint64_t>(img.base, static_cast<uint32_t>(entry_rva));
            if (fn_va == 0)
                break;
            const uint64_t fn_rva = image_va_to_rva(img, fn_va, "TLS callback target");
            raw_cbs.push_back(reinterpret_cast<TlsCallbackRaw>(img.base + fn_rva));
            cb_vas.push_back(fn_va);
        }
    }

    const uint32_t align_code = (tls->characteristics >> 20) & 0xFu;
    const uint32_t align = align_code ? (1u << (align_code - 1)) : 16u;

    desc.has_tls = true;
    desc.raw_template = tmpl_ptr;
    desc.raw_size = static_cast<uint32_t>(raw_bytes);
    desc.zero_fill = tls->zero_fill_size;
    desc.alignment = std::max(align, 16u);
    desc.tls_callbacks = std::move(raw_cbs);
    desc.reserve_slot_zero = img.is_main;

    img.tls.present = true;
    img.tls.dir_rva = dir.rva;
    img.tls.raw_start_va = tls->raw_start_va;
    img.tls.raw_end_va = tls->raw_end_va;
    img.tls.index_va = tls->index_va;
    img.tls.callbacks_va = tls->callbacks_va;
    img.tls.raw_size = static_cast<uint32_t>(raw_bytes);
    img.tls.zero_fill = tls->zero_fill_size;
    img.tls.alignment = desc.alignment;
    img.tls.slot = kInvalidTlsSlot; // assigned when the module is registered with the gate
    img.tls.callback_vas = std::move(cb_vas);
}

void PeLoader::setup_exception_directory(PeImage& img, const void* pe_hdr) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);
    const auto dir = data_dir_at(hdr, pe::kDataDirException);
    if (dir.size == 0 || dir.rva == 0)
        return;
    check_bounds(img.name, dir.rva, dir.size, img.image_size, "exception directory");
    const uint32_t count = dir.size / sizeof(pe::RuntimeFunction);
    const auto* rf = rva_ptr<const pe::RuntimeFunction>(img.base, dir.rva);
    uint32_t prev_end = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const pe::RuntimeFunction& e = rf[i];
        if (e.begin_rva >= e.end_rva || e.end_rva > img.image_size || e.unwind_rva >= img.image_size ||
            e.begin_rva < prev_end) {
            char what[160];
            std::snprintf(what, sizeof what,
                          ": exception directory record %u [0x%x, 0x%x) unwind 0x%x is out of bounds or out of order",
                          i, e.begin_rva, e.end_rva, e.unwind_rva);
            throw std::runtime_error(img.name + what);
        }
        prev_end = e.end_rva;
    }
    img.runtime_functions = rf;
    img.runtime_function_count = count;
}

void PeLoader::parse_export_directory(PeImage& img, const void* pe_hdr) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);
    const auto dir = data_dir_at(hdr, pe::kDataDirExport);
    if (dir.size == 0 || dir.rva == 0)
        return;
    check_bounds(img.name, dir.rva, sizeof(pe::ExportDir), img.image_size, "export directory");

    auto read_unaligned = []<typename T>(const uint8_t* base, size_t index) noexcept -> T {
        T value{};
        std::memcpy(&value, base + index * sizeof(T), sizeof(T));
        return value;
    };

    pe::ExportDir ed{};
    std::memcpy(&ed, rva_ptr<uint8_t>(img.base, dir.rva), sizeof(ed));
    check_bounds(img.name, ed.functions_rva, static_cast<uint64_t>(ed.num_functions) * sizeof(uint32_t), img.image_size,
                 "export address table");
    check_bounds(img.name, ed.names_rva, static_cast<uint64_t>(ed.num_names) * sizeof(uint32_t), img.image_size,
                 "export name pointer table");
    check_bounds(img.name, ed.ordinals_rva, static_cast<uint64_t>(ed.num_names) * sizeof(uint16_t), img.image_size,
                 "export ordinal table");

    const auto* funcs = rva_ptr<uint8_t>(img.base, ed.functions_rva);
    const auto* names = rva_ptr<uint8_t>(img.base, ed.names_rva);
    const auto* ords = rva_ptr<uint8_t>(img.base, ed.ordinals_rva);

    const uint64_t dir_lo = dir.rva;
    const uint64_t dir_hi = dir_lo + dir.size;

    for (uint32_t i = 0; i < ed.num_functions; ++i) {
        const uint32_t rva = read_unaligned.template operator()<uint32_t>(funcs, i);
        if (rva == 0)
            continue;
        const uint16_t ord = static_cast<uint16_t>(ed.ordinal_base + i);
        if (rva >= dir_lo && rva < dir_hi) {
            img.forwarders_by_ordinal[ord] =
                read_bounded_cstr(img.name, img.base, img.image_size, rva, "forwarded export");
        } else if (rva >= img.image_size) {
            throw std::runtime_error(img.name + ": export ordinal #" + std::to_string(ord) + " out of bounds");
        } else {
            img.exports_by_ordinal[ord] = img.base + rva;
        }
    }

    for (uint32_t i = 0; i < ed.num_names; ++i) {
        const uint16_t idx = read_unaligned.template operator()<uint16_t>(ords, i);
        if (idx >= ed.num_functions) {
            throw std::runtime_error(img.name + ": export ordinal index out of range");
        }
        const uint32_t rva = read_unaligned.template operator()<uint32_t>(funcs, idx);
        if (rva == 0)
            continue;
        const uint32_t name_rva = read_unaligned.template operator()<uint32_t>(names, i);
        const std::string ename = read_bounded_cstr(img.name, img.base, img.image_size, name_rva, "export name");
        if (rva >= dir_lo && rva < dir_hi) {
            img.forwarders_by_name[ename] =
                read_bounded_cstr(img.name, img.base, img.image_size, rva, "forwarded export");
        } else if (rva >= img.image_size) {
            throw std::runtime_error(img.name + ": export " + ename + " out of bounds");
        } else {
            img.exports_by_name[ename] = img.base + rva;
        }
    }
}

std::filesystem::path PeLoader::locate_dll_on_disk(const std::string& dll_name) const {
    if (config_.dll_search_dir.empty())
        return {};
    // One directory scan per DLL name, not one per import naming it.
    const std::string want = ascii_lower(dll_name);
    if (auto it = disk_cache_.find(want); it != disk_cache_.end())
        return it->second;
    std::filesystem::path found;
    std::error_code ec;
    const auto direct = config_.dll_search_dir / dll_name;
    if (std::filesystem::is_regular_file(direct, ec)) {
        found = direct;
    } else {
        for (const auto& entry : std::filesystem::directory_iterator(config_.dll_search_dir, ec)) {
            if (entry.is_regular_file(ec) && ascii_lower(entry.path().filename().string()) == want) {
                found = entry.path();
                break;
            }
        }
    }
    disk_cache_.emplace(want, found);
    return found;
}

void* PeLoader::follow_forwarder(const std::string& target_spec, ImportSource& out_source, int depth) {
    if (depth >= 8)
        return nullptr;
    const size_t dot = target_spec.rfind('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= target_spec.size())
        return nullptr;

    std::string dll_part = target_spec.substr(0, dot);
    const std::string sym_part = target_spec.substr(dot + 1);
    std::string dll_lower = ascii_lower(dll_part);
    if (dll_lower.size() < 4 || dll_lower.compare(dll_lower.size() - 4, 4, ".dll") != 0) {
        dll_lower += ".dll";
    }

    if (void* fn = registry_.lookup(dll_lower, sym_part)) {
        out_source = ImportSource::HostRegistry;
        return fn;
    }

    PeImage* dep = find_any(dll_lower);
    if (!dep && config_.auto_load_dlls) {
        auto disk = locate_dll_on_disk(dll_lower);
        if (disk.empty())
            disk = locate_dll_on_disk(dll_part);
        if (!disk.empty()) {
            dep = &load_file(disk, /*is_main=*/false);
        }
    }
    if (!dep)
        return nullptr;

    uint16_t ord = 0;
    if (parse_ordinal_string(sym_part, ord)) {
        if (auto it = dep->exports_by_ordinal.find(ord); it != dep->exports_by_ordinal.end()) {
            out_source = ImportSource::PeModule;
            forward_target_ = dep;
            return it->second;
        }
        if (auto it = dep->forwarders_by_ordinal.find(ord); it != dep->forwarders_by_ordinal.end()) {
            return follow_forwarder(it->second, out_source, depth + 1);
        }
    } else {
        if (auto it = dep->exports_by_name.find(sym_part); it != dep->exports_by_name.end()) {
            out_source = ImportSource::PeModule;
            forward_target_ = dep;
            return it->second;
        }
        if (auto it = dep->forwarders_by_name.find(sym_part); it != dep->forwarders_by_name.end()) {
            return follow_forwarder(it->second, out_source, depth + 1);
        }
    }
    return nullptr;
}

void* PeLoader::resolve_symbol(PeImage& importer, const std::string& dll, bool by_ordinal, uint16_t ordinal,
                               const std::string& name) {
    const std::string dll_lower = ascii_lower(dll);
    const std::string sym_key = by_ordinal ? ("#" + std::to_string(ordinal)) : name;

    // 1. Host import registry (ms_abi host functions).
    if (void* host_fn = registry_.lookup(dll_lower, sym_key)) {
        importer.imports.push_back({dll, sym_key, ImportSource::HostRegistry});
        return host_fn;
    }

    // 2. Loaded PE module (or auto-loaded from dll_search_dir if enabled).
    PeImage* dep = find_any(dll_lower);
    if (!dep && config_.auto_load_dlls) {
        const auto disk = locate_dll_on_disk(dll);
        if (!disk.empty()) {
            dep = &load_file(disk, /*is_main=*/false);
        }
    }
    if (dep && dep != &importer && std::find(importer.deps.begin(), importer.deps.end(), dep) == importer.deps.end()) {
        importer.deps.push_back(dep);
    }
    if (dep) {
        if (by_ordinal) {
            if (auto it = dep->exports_by_ordinal.find(ordinal); it != dep->exports_by_ordinal.end()) {
                importer.imports.push_back({dll, sym_key, ImportSource::PeModule});
                return it->second;
            }
            if (auto it = dep->forwarders_by_ordinal.find(ordinal); it != dep->forwarders_by_ordinal.end()) {
                ImportSource src = ImportSource::UnimplementedStub;
                if (void* fn = follow_forwarder(it->second, src, 0)) {
                    importer.imports.push_back({dll, sym_key, src});
                    return fn;
                }
            }
        } else {
            if (auto it = dep->exports_by_name.find(name); it != dep->exports_by_name.end()) {
                importer.imports.push_back({dll, sym_key, ImportSource::PeModule});
                return it->second;
            }
            if (auto it = dep->forwarders_by_name.find(name); it != dep->forwarders_by_name.end()) {
                ImportSource src = ImportSource::UnimplementedStub;
                if (void* fn = follow_forwarder(it->second, src, 0)) {
                    importer.imports.push_back({dll, sym_key, src});
                    return fn;
                }
            }
        }
    }

    // 3. Unimplemented import -> per-import stopping stub.
    importer.imports.push_back({dll, sym_key, ImportSource::UnimplementedStub});
    return stubs_.get_or_create(dll, sym_key);
}

void PeLoader::bind_all_imports(PeImage& img, const void* pe_hdr) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);

    auto bind_table = [&](const std::string& dll, uint64_t ilt_rva, uint64_t iat_rva) {
        for (;; ilt_rva += sizeof(uint64_t), iat_rva += sizeof(uint64_t)) {
            check_bounds(img.name, ilt_rva, sizeof(uint64_t), img.image_size, "ILT entry");
            check_bounds(img.name, iat_rva, sizeof(uint64_t), img.image_size, "IAT entry");
            const uint64_t entry = *rva_ptr<uint64_t>(img.base, static_cast<uint32_t>(ilt_rva));
            if (entry == 0)
                break;

            const bool by_ord = (entry & pe::kImportByOrdinalFlag) != 0;
            uint16_t ord = 0;
            std::string sym_name;
            if (by_ord) {
                ord = static_cast<uint16_t>(entry & 0xFFFFu);
            } else {
                check_bounds(img.name, entry, sizeof(uint16_t), img.image_size, "import hint");
                sym_name = read_bounded_cstr(img.name, img.base, img.image_size,
                                             static_cast<uint32_t>(entry) + sizeof(uint16_t), "import symbol name");
            }
            void* target = resolve_symbol(img, dll, by_ord, ord, sym_name);
            *rva_ptr<uint64_t>(img.base, static_cast<uint32_t>(iat_rva)) = reinterpret_cast<uint64_t>(target);
        }
    };

    const auto idir = data_dir_at(hdr, pe::kDataDirImport);
    if (idir.size != 0 && idir.rva != 0) {
        for (uint64_t i = 0;; ++i) {
            const uint64_t rva = idir.rva + i * sizeof(pe::ImportDesc);
            check_bounds(img.name, rva, sizeof(pe::ImportDesc), img.image_size, "import descriptor");
            const auto* d = rva_ptr<pe::ImportDesc>(img.base, static_cast<uint32_t>(rva));
            if (d->name_rva == 0)
                break;
            const std::string dll =
                read_bounded_cstr(img.name, img.base, img.image_size, d->name_rva, "imported DLL name");
            const uint32_t lookup_rva = d->ilt_rva ? d->ilt_rva : d->iat_rva;
            bind_table(dll, lookup_rva, d->iat_rva);
        }
    }

    const auto ddir = data_dir_at(hdr, pe::kDataDirDelayImport);
    if (ddir.size != 0 && ddir.rva != 0) {
        for (uint64_t i = 0;; ++i) {
            const uint64_t rva = ddir.rva + i * sizeof(pe::DelayImportDesc);
            check_bounds(img.name, rva, sizeof(pe::DelayImportDesc), img.image_size, "delay-import descriptor");
            const auto* d = rva_ptr<pe::DelayImportDesc>(img.base, static_cast<uint32_t>(rva));
            if (d->name_rva == 0)
                break;
            if ((d->attributes & 1u) == 0) {
                throw std::runtime_error(img.name + ": delay-import descriptor lacks RVA bit");
            }
            if (!d->iat_rva || !d->int_rva) {
                throw std::runtime_error(img.name + ": delay-import descriptor missing IAT/INT");
            }
            const std::string dll =
                read_bounded_cstr(img.name, img.base, img.image_size, d->name_rva, "delay-imported DLL");
            bind_table(dll, d->int_rva, d->iat_rva);
        }
    }
}

void PeLoader::apply_section_protections(PeImage& img, const void* pe_hdr) {
    const auto* hdr = static_cast<const pe::PeHeaders64*>(pe_hdr);
    constexpr uint64_t ps = os::kVmPage;

    auto protect_span = [&](uint32_t rva, uint64_t len, os::Access access) {
        if (len == 0 || rva >= img.image_size)
            return;
        len = std::min<uint64_t>(len, img.image_size - rva);
        const uint64_t lo = reinterpret_cast<uint64_t>(img.base + rva) & ~(ps - 1);
        const uint64_t hi = (reinterpret_cast<uint64_t>(img.base + rva) + len + ps - 1) & ~(ps - 1);
        if (const os::VmResult r = os::protect(lo, hi - lo, access); r != os::VmResult::ok) {
            throw std::runtime_error(img.name + ": " + vm_failure("protect", r));
        }
    };

    protect_span(0, hdr->opt.headers_size, os::Access::read);

    for (const auto& s : img.sections) {
        const uint64_t len = s.virtual_size ? s.virtual_size : s.raw_size;
        protect_span(s.rva, len, access_from_pe_characteristics(s.characteristics));
    }
}

bool PeLoader::patch_code(PeImage& img, uint32_t rva, const std::vector<uint8_t>& expect,
                          const std::vector<uint8_t>& bytes, std::string& err) {
    std::lock_guard lk(loader_lock());
    if (img.state != ModuleState::Bound || img.activated) {
        err = img.name + ": a code patch is applied before the image's initialisers run";
        return false;
    }
    if (bytes.empty() || expect.size() != bytes.size()) {
        err = img.name + ": a code patch replaces as many bytes as it expects";
        return false;
    }
    const MappedSection* sec = nullptr;
    for (const auto& s : img.sections) {
        const uint64_t len = s.virtual_size ? s.virtual_size : s.raw_size;
        if (rva >= s.rva && uint64_t(rva) + bytes.size() <= s.rva + len)
            sec = &s;
    }
    if (!sec) {
        err = img.name + ": +0x" + std::to_string(rva) + " is not inside one section";
        return false;
    }
    uint8_t* at = img.base + rva;
    if (std::memcmp(at, expect.data(), expect.size()) != 0) {
        err = img.name + ": the bytes at the site are not the stock bytes the patch was bound to";
        return false;
    }
    const os::Access access = access_from_pe_characteristics(sec->characteristics);
    constexpr uint64_t ps = os::kVmPage;
    const uint64_t lo = reinterpret_cast<uint64_t>(at) & ~(ps - 1);
    const uint64_t hi = (reinterpret_cast<uint64_t>(at) + bytes.size() + ps - 1) & ~(ps - 1);
    if (const os::VmResult r = os::protect(lo, hi - lo, os::Access::read_write); r != os::VmResult::ok) {
        err = img.name + ": " + vm_failure("protect", r);
        return false;
    }
    std::memcpy(at, bytes.data(), bytes.size());
    if (const os::VmResult r = os::protect(lo, hi - lo, access); r != os::VmResult::ok)
        throw std::runtime_error(img.name + ": " + vm_failure("protect restoring a patched section", r));
    return true;
}

void PeLoader::activate_modules() {
    std::lock_guard lk(loader_lock());
    verify_guest_entry_gate(reinterpret_cast<const void*>(this));
    // Static loads: the process's start (the main executable and the modules loaded with it), not an entry point.
    const bool process_start = attach_depth_ == 0 && main_image_ && main_image_->state == ModuleState::Bound;

    // By index: an entry point may load and initialise further modules, which appends to the list.
    for (size_t i = 0; i < activation_order_.size(); ++i) {
        PeImage* img = activation_order_[i];
        if (img->state != ModuleState::Bound)
            continue;
        for (PeImage* dep : img->deps) {
            // Attaching: an import cycle, or a module whose entry point is loading this one (as on Windows).
            if (dep->state != ModuleState::Active && dep->state != ModuleState::Attaching)
                fail_activation(*img, "it imports " + dep->name + ", which is not initialised");
        }
        img->state = ModuleState::Attaching;
        ++attach_depth_;
        bool ok = false;
        try {
            ok = ModuleList::global().process_attach(img->module_id, process_start);
        } catch (...) {
            --attach_depth_;
            throw;
        }
        --attach_depth_;
        if (!ok)
            fail_activation(*img, "DllMain(DLL_PROCESS_ATTACH) returned FALSE");
        img->state = ModuleState::Active;
        img->activated = true;
        attach_order_.push_back(img);
    }
}

void PeLoader::fail_activation(PeImage& img, const std::string& why) {
    // The failed module and every loaded, uninitialised module that imports it (directly or not) go back to
    // unloaded, so that nothing reachable refers to a module whose initialiser did not succeed.
    std::vector<PeImage*> doomed{&img};
    for (bool grew = true; grew;) {
        grew = false;
        for (PeImage* m : activation_order_) {
            if (m->state != ModuleState::Bound || std::find(doomed.begin(), doomed.end(), m) != doomed.end())
                continue;
            for (PeImage* d : m->deps) {
                if (std::find(doomed.begin(), doomed.end(), d) != doomed.end()) {
                    doomed.push_back(m);
                    grew = true;
                    break;
                }
            }
        }
    }
    std::string names;
    for (PeImage* m : doomed) {
        names += (names.empty() ? "" : ", ") + m->name;
        rollback(*m);
    }
    throw std::runtime_error(img.name + ": " + why + "; unloaded: " + names);
}

void PeLoader::process_detach(bool process_terminating) {
    std::lock_guard lk(loader_lock());
    verify_guest_entry_gate(reinterpret_cast<const void*>(this));
    for (auto it = attach_order_.rbegin(); it != attach_order_.rend(); ++it) {
        PeImage* img = *it;
        if (img->state != ModuleState::Active)
            continue;
        img->state = ModuleState::Detached;
        img->activated = false;
        ModuleList::global().process_detach(img->module_id, process_terminating);
    }
}

std::vector<PeImage*> PeLoader::modules() const {
    std::lock_guard lk(loader_lock());
    std::vector<PeImage*> out;
    out.reserve(modules_.size());
    for (const auto& m : modules_)
        if (m->state != ModuleState::Mapping && m->state != ModuleState::Failed)
            out.push_back(m.get());
    return out;
}

std::vector<PeImage*> PeLoader::activation_order() const {
    std::lock_guard lk(loader_lock());
    std::vector<PeImage*> out;
    for (PeImage* m : activation_order_)
        if (m->state != ModuleState::Mapping && m->state != ModuleState::Failed)
            out.push_back(m);
    return out;
}

PeImage* PeLoader::find_any(const std::string& dll_lower) const {
    auto it = by_lower_name_.find(dll_lower);
    return it == by_lower_name_.end() ? nullptr : it->second;
}

PeImage& PeLoader::load_library(const std::filesystem::path& dll_path) {
    std::lock_guard lk(loader_lock());
    verify_guest_entry_gate(reinterpret_cast<const void*>(this));
    PeImage& img = load_file(dll_path, /*is_main=*/false);
    activate_modules();
    if (img.state != ModuleState::Active && img.state != ModuleState::Attaching)
        throw std::runtime_error(img.name + ": not initialised");
    return img;
}

PeImage* PeLoader::find_ready_module(const std::string& dll_lower) const {
    std::lock_guard lk(loader_lock());
    PeImage* m = find_any(dll_lower);
    // Attaching is only visible to the thread running its initialiser: every other thread waits on the lock.
    return (m && (m->state == ModuleState::Active || m->state == ModuleState::Attaching)) ? m : nullptr;
}

PeImage* PeLoader::find_module(const std::string& dll_lower) const {
    std::lock_guard lk(loader_lock());
    PeImage* m = find_any(dll_lower);
    return (m && m->state != ModuleState::Mapping && m->state != ModuleState::Failed) ? m : nullptr;
}

void* PeLoader::forwarded_export(const std::string& spec) {
    // The module the forwarder ends in must be initialised before its address is handed out, whether this lookup
    // loaded it or it was already loaded and not yet initialised.
    ImportSource src = ImportSource::UnimplementedStub;
    forward_target_ = nullptr;
    void* p = follow_forwarder(spec, src, 0);
    PeImage* target = forward_target_;
    if (!p || !target || target->state == ModuleState::Active || target->state == ModuleState::Attaching)
        return p;
    if (GuestThread::current() == nullptr)
        throw std::runtime_error("a forwarded export resolves into " + target->name +
                                 ", which is not initialised, on a thread outside the guest gate");
    activate_modules();
    return target->state == ModuleState::Active ? p : nullptr;
}

void* PeLoader::find_export(const PeImage& img, const std::string& symbol) {
    std::lock_guard lk(loader_lock());
    if (auto it = img.exports_by_name.find(symbol); it != img.exports_by_name.end()) {
        return it->second;
    }
    if (auto it = img.forwarders_by_name.find(symbol); it != img.forwarders_by_name.end()) {
        return forwarded_export(it->second);
    }
    return nullptr;
}

void* PeLoader::find_export_ordinal(const PeImage& img, uint16_t ordinal) {
    std::lock_guard lk(loader_lock());
    if (auto it = img.exports_by_ordinal.find(ordinal); it != img.exports_by_ordinal.end()) {
        return it->second;
    }
    if (auto it = img.forwarders_by_ordinal.find(ordinal); it != img.forwarders_by_ordinal.end()) {
        return forwarded_export(it->second);
    }
    return nullptr;
}

void PeLoader::publish_spans(std::vector<AddrSpan> spans) {
    auto snap = std::make_unique<SpanSnapshot>();
    snap->spans = std::move(spans);
    spans_snap_.store(snap.get(), std::memory_order_seq_cst);
    span_snaps_.push_back(std::move(snap));
    // A reader that incremented before this point may hold the previous snapshot; one that increments later sees
    // the new one (both sides are sequentially consistent). Readers are a few dozen instructions.
    while (span_readers_.load(std::memory_order_seq_cst) != 0)
        std::this_thread::yield();
}

const PeLoader::AddrSpan* PeLoader::find_span(const SpanSnapshot* snap, uint64_t va) const noexcept {
    if (!snap)
        return nullptr;
    for (const AddrSpan& s : snap->spans)
        if (va >= s.base && va - s.base < s.size)
            return &s;
    return nullptr;
}

namespace {
// Counts a lock-free reader of the span snapshot for as long as it is in scope.
struct SpanReader {
    std::atomic<int>& n;
    explicit SpanReader(std::atomic<int>& c) noexcept : n(c) { n.fetch_add(1, std::memory_order_seq_cst); }
    ~SpanReader() { n.fetch_sub(1, std::memory_order_seq_cst); }
};
} // namespace

const pe::RuntimeFunction* PeLoader::lookup_function_entry(uint64_t pc, uint64_t* image_base) const noexcept {
    SpanReader r(span_readers_);
    const AddrSpan* s = find_span(spans_snap_.load(std::memory_order_seq_cst), pc);
    if (image_base)
        *image_base = s ? s->base : 0;
    if (!s || !s->pdata)
        return nullptr;
    const uint32_t rva = static_cast<uint32_t>(pc - s->base);
    // Last record whose begin <= rva, then check rva < end.
    size_t lo = 0, hi = s->pdata_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (s->pdata[mid].begin_rva <= rva)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0)
        return nullptr;
    const pe::RuntimeFunction* e = &s->pdata[lo - 1];
    return rva < e->end_rva ? e : nullptr;
}

bool PeLoader::locate_address_signal_safe(uint64_t va, const char** module_name, uint32_t* rva) const noexcept {
    SpanReader r(span_readers_);
    const AddrSpan* s = find_span(spans_snap_.load(std::memory_order_seq_cst), va);
    if (!s)
        return false;
    if (module_name)
        *module_name = s->name;
    if (rva)
        *rva = static_cast<uint32_t>(va - s->base);
    return true;
}

bool PeLoader::locate_address(uint64_t va, std::string& module_name, uint32_t& rva) const {
    const char* name = nullptr;
    if (!locate_address_signal_safe(va, &name, &rva))
        return false;
    module_name = name;
    return true;
}

namespace {
void (*g_exit_reporter)(uint32_t) = nullptr;
}

void set_exit_reporter(void (*fn)(uint32_t exit_code)) {
    g_exit_reporter = fn;
}

void end_process(PeLoader* loader, uint32_t exit_code, const ProcessExitSteps& steps) {
    if (g_exit_reporter)
        g_exit_reporter(exit_code);
    auto say = [](const char* text) { os::write_all(os::standard_error(), text, std::strlen(text)); };
    const ExitStopResult r = GuestThread::stop_others_for_exit();
    bool all_stopped = r.unstopped == 0 && !r.loader_busy;
    if (r.loader_busy)
        say("[host] exit: a thread held the loader lock (inside a DLL notification) past the stop deadline; "
            "DLL_PROCESS_DETACH is skipped\n");
    else if (!all_stopped)
        say("[host] exit: a guest thread did not reach a safe point to stop; DLL_PROCESS_DETACH is skipped\n");
    if (all_stopped && steps.stop_outside_gate && !steps.stop_outside_gate(r)) {
        all_stopped = false;
        say("[host] exit: a thread outside the gate could not be stopped; DLL_PROCESS_DETACH is skipped\n");
    }
    bool detached = false;
    if (all_stopped && loader) {
        if (GuestThread::current()) {
            loader->process_detach(/*process_terminating=*/true);
            detached = true;
        } else {
            say("[host] exit: process exit outside the guest gate; DLL_PROCESS_DETACH is skipped\n");
        }
    }
    if (steps.before_end)
        steps.before_end(detached);
    os::exit_now(static_cast<int>(exit_code));
}

} // namespace host
