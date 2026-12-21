#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "loader/import_registry.h"
#include "loader/pe_format.h"
#include "os/unwind.h"
#include "threads/guest_thread.h"

namespace host {

enum class ImportSource {
    HostRegistry,
    PeModule,
    UnimplementedStub,
};

struct BoundImport {
    std::string dll;
    std::string symbol; // name or "#ordinal"
    ImportSource source = ImportSource::UnimplementedStub;
};

struct MappedSection {
    std::string name;
    uint32_t rva = 0;
    uint32_t virtual_size = 0;
    uint32_t raw_size = 0;
    uint32_t characteristics = 0;
};

struct MappedTls {
    bool present = false;
    uint32_t dir_rva = 0;
    uint64_t raw_start_va = 0;
    uint64_t raw_end_va = 0;
    uint64_t index_va = 0;
    uint64_t callbacks_va = 0;
    uint32_t raw_size = 0;
    uint32_t zero_fill = 0;
    uint32_t alignment = 16;
    uint32_t slot = kInvalidTlsSlot;
    std::vector<uint64_t> callback_vas;
};

// Where a module is in its life. Only Bound, Attaching and Active modules are visible through modules(),
// find_module() and locate_address(); a Failed module has been rolled back (unmapped, its TLS slot released) and a
// later load of the same name maps it afresh.
enum class ModuleState : uint8_t {
    Mapping,   // being mapped, relocated and bound (reachable only by the load in progress, for import cycles)
    Bound,     // loaded; its initialiser has not run
    Attaching, // DLL_PROCESS_ATTACH in progress on some thread
    Active,    // initialised
    Failed,    // rolled back after a failed load or initialiser
    Detached,  // DLL_PROCESS_DETACH delivered
};

struct PeImage {
    std::string name;
    std::string lower_name;
    std::filesystem::path path;
    uint8_t* base = nullptr;
    uint64_t mapped_size = 0; // 64 KiB-rounded reservation/mapping size
    bool uses_window = false; // true: claimed via os::claim_window; false: mapped via os::map_zeroed
    uint64_t preferred_base = 0;
    uint32_t image_size = 0;
    uint32_t entry_rva = 0;
    bool is_dll = false;
    bool is_main = false;
    bool relocated = false;
    size_t reloc_count = 0;
    bool activated = false; // true while state == Active
    ModuleState state = ModuleState::Mapping;
    ModuleId module_id = kInvalidModule;
    std::vector<PeImage*> deps; // PE modules this image's imports were bound into

    // The exception directory (x64 RUNTIME_FUNCTION records), validated at load: in bounds and sorted.
    const pe::RuntimeFunction* runtime_functions = nullptr;
    uint32_t runtime_function_count = 0;
    os::UnwindTable unwind_table = nullptr;

    std::vector<MappedSection> sections;
    std::vector<BoundImport> imports;
    std::unordered_map<std::string, void*> exports_by_name;
    std::unordered_map<uint16_t, void*> exports_by_ordinal;
    std::unordered_map<std::string, std::string> forwarders_by_name;
    std::unordered_map<uint16_t, std::string> forwarders_by_ordinal;
    MappedTls tls;

    uint64_t entry_va() const noexcept { return entry_rva ? reinterpret_cast<uint64_t>(base) + entry_rva : 0; }
};

struct PeLoaderConfig {
    std::filesystem::path dll_search_dir;
    bool auto_load_dlls = true;
    bool force_relocate_main = false;
};

// Multi-module Win64 PE32+ loader for native Linux ELF processes.
// Loading (load_main / load_dll) maps, relocates, registers TLS slots, and binds imports
// WITHOUT executing any code inside any PE image.
// activate_modules() runs TLS process-attach callbacks and DllMain from inside a GuestThread gate.
class PeLoader {
  public:
    explicit PeLoader(ImportRegistry& registry, PeLoaderConfig config = {});
    PeLoader(const PeLoader&) = delete;
    PeLoader& operator=(const PeLoader&) = delete;
    ~PeLoader();

    // Loads the main PE executable (preferred base if free, static TLS slot 0).
    PeImage& load_main(const std::filesystem::path& exe_path);

    // Loads an additional PE module/DLL (mapped wherever it fits, static TLS slot >= 1).
    PeImage& load_dll(const std::filesystem::path& dll_path);

    // Runs TLS DLL_PROCESS_ATTACH callbacks and DllMain(DLL_PROCESS_ATTACH) for every loaded module not yet
    // initialised, dependencies before dependents. Calling thread MUST be inside the GuestThread gate.
    // Process start is the call that initialises the main executable, outside any entry point: its modules get a
    // non-null lpReserved (static loads). Every later call, one from inside an entry point, and every call on a
    // loader without a main executable is a LoadLibrary: null.
    // A DllMain returning FALSE gets DLL_PROCESS_DETACH, and that module and the loaded-but-uninitialised modules
    // that import it are rolled back (unmapped, TLS released) before this throws; a later load maps them afresh.
    // A named code patch (mod system design, "Patch"): writes `bytes` at `rva` of a loaded image whose initialisers
    // have not run, where the image holds `expect` (the stock bytes). The range lies in one section; its protection
    // is restored afterwards. False with the reason otherwise, and nothing written.
    bool patch_code(PeImage& img, uint32_t rva, const std::vector<uint8_t>& expect, const std::vector<uint8_t>& bytes,
                    std::string& err);
    void activate_modules();

    // ExitProcess's step 3: DLL_PROCESS_DETACH (TLS callbacks, then DllMain with reserved = 1 when the process is
    // ending) to every initialised module, in reverse initialisation order, on the calling gated thread.
    void process_detach(bool process_terminating = true);

    // Loaded modules (Bound, Attaching or Active), in load order. A snapshot: safe while other threads load.
    std::vector<PeImage*> modules() const;
    // The same modules in the order activate_modules initialises them.
    std::vector<PeImage*> activation_order() const;

    // LoadLibrary: load, then initialise, under one hold of the loader lock, on a gated thread. Another thread's
    // lookup never sees the module between the two. Throws (after rollback) when loading or DllMain fails.
    PeImage& load_library(const std::filesystem::path& dll_path);
    // GetModuleHandle / LoadLibrary's already-loaded shortcut: an initialised module only (or one whose initialiser
    // is running on this very thread). A module loaded but not initialised is not handed to guest code.
    PeImage* find_ready_module(const std::string& dll_lower) const;

    // Any loaded module, initialised or not (host set-up and diagnostics).
    PeImage* find_module(const std::string& dll_lower) const;
    // Exports by name or ordinal. A forwarder whose target module is not loaded loads it; that module is initialised
    // before the address is returned (so the calling thread must be inside the gate when that happens).
    void* find_export(const PeImage& img, const std::string& symbol);
    void* find_export_ordinal(const PeImage& img, uint16_t ordinal);

    // Thread-safe VA -> (module name, RVA) lookup used by unimplemented-import traps.
    bool locate_address(uint64_t va, std::string& module_name, uint32_t& rva) const;

    // RtlLookupFunctionEntry: the RUNTIME_FUNCTION record whose [begin, end) holds `pc`, from the exception
    // directory of the loaded module containing it; nullptr for a leaf function (no record) or an address in no
    // module. `image_base` receives the module's base when the address is in a module, else 0.
    // Takes no lock and allocates nothing: safe in a signal handler, also while another thread holds every loader
    // lock or this thread was interrupted inside the loader.
    const pe::RuntimeFunction* lookup_function_entry(uint64_t pc, uint64_t* image_base) const noexcept;
    // locate_address for a signal handler: the module's name (valid until the loader is destroyed) and the RVA.
    bool locate_address_signal_safe(uint64_t va, const char** module_name, uint32_t* rva) const noexcept;

  private:
    PeImage& load_file(const std::filesystem::path& path, bool is_main);
    PeImage* find_any(const std::string& dll_lower) const; // includes modules still being mapped
    void setup_exception_directory(PeImage& img, const void* pe_hdr);
    void rollback(PeImage& img);
    [[noreturn]] void fail_activation(PeImage& img, const std::string& why);
    void* forwarded_export(const std::string& spec);
    PeImage* forward_target_ = nullptr; // the module the last followed forwarder ended in
    PeImage& map_and_parse(const std::filesystem::path& path, bool is_main);
    void apply_base_relocations(PeImage& img, const void* pe_hdr);
    void setup_tls_descriptor(PeImage& img, const void* pe_hdr, ModuleDesc& desc);
    void parse_export_directory(PeImage& img, const void* pe_hdr);
    void bind_all_imports(PeImage& img, const void* pe_hdr);
    void* resolve_symbol(PeImage& importer, const std::string& dll, bool by_ordinal, uint16_t ordinal,
                         const std::string& name);
    void* follow_forwarder(const std::string& target_spec, ImportSource& out_source, int depth);
    void apply_section_protections(PeImage& img, const void* pe_hdr);
    std::filesystem::path locate_dll_on_disk(const std::string& dll_name) const;

    ImportRegistry& registry_;
    PeLoaderConfig config_;
    StubPool stubs_;
    // Guarded by host::loader_lock(). Images are never freed before the loader: a rolled-back image stays as a
    // Failed record, so references and iteration by index stay valid while entry points load more modules.
    std::vector<std::unique_ptr<PeImage>> modules_;
    std::unordered_map<std::string, PeImage*> by_lower_name_;
    std::vector<PeImage*> activation_order_;
    std::vector<PeImage*> attach_order_; // successful process attaches, in completion order
    std::vector<PeImage*> txn_images_;   // mapped by the load in progress (rolled back together on failure)
    int txn_depth_ = 0;
    int attach_depth_ = 0; // process attaches in progress on the loading thread (an entry point is running)
    PeImage* main_image_ = nullptr;
    mutable std::unordered_map<std::string, std::filesystem::path> disk_cache_; // lower name -> file ("" = none)
    bool main_loaded_ = false;

    // Address spans of the loaded modules, published as immutable snapshots: readers take no lock (so a signal
    // handler may read them while any thread holds any loader lock). A new snapshot replaces the old one on each
    // commit or rollback; a module is unmapped only after every reader that might have seen it has left.
    // Snapshots and the names they point at (PeImage::name, never freed before the loader) live until the loader.
    struct AddrSpan {
        uint64_t base = 0;
        uint32_t size = 0;
        const char* name = nullptr;
        const pe::RuntimeFunction* pdata = nullptr;
        uint32_t pdata_count = 0;
    };
    struct SpanSnapshot {
        std::vector<AddrSpan> spans;
    };
    void publish_spans(std::vector<AddrSpan> spans); // under loader_lock(); waits out readers of the previous one
    const AddrSpan* find_span(const SpanSnapshot* snap, uint64_t va) const noexcept;
    std::atomic<const SpanSnapshot*> spans_snap_{nullptr};
    mutable std::atomic<int> span_readers_{0};
    std::vector<std::unique_ptr<SpanSnapshot>> span_snaps_; // every snapshot ever published (owned)
};

// The end of the process, shared by ExitProcess and the C runtime's exit, _exit and quick_exit (each does its own
// work first: atexit callbacks and stream flush for exit, at_quick_exit callbacks for quick_exit). Order:
//   1. every other gated thread stops at a safe point (GuestThread::stop_others_for_exit; the loader lock is
//      held from here to the end; threads holding an unmarked host wait or exit_veto_enter() are left running);
//   2. `stop_outside_gate`: the caller stops the threads it knows outside the gate, skipping those already stopped
//      (GuestThread::was_stopped_for_exit), requiring a declared safe point (ExitParkPoint) or confirmed exit; it
//      returns false if one may still be running;
//   3. if every thread is stopped: DLL_PROCESS_DETACH to every initialised module on this thread (lpReserved
//      non-null); otherwise process detach is skipped, said on stderr with write(2), never run against a process
//      that is only partly stopped;
//   4. `before_end(detached)`: the caller's last words (stream flush, run log) - only what is safe when not
//      detached if `detached` is false;
//   5. exit_group(exit_code).
// Called on a gated thread. Never returns.
struct ProcessExitSteps {
    std::function<bool(const ExitStopResult&)> stop_outside_gate;
    std::function<void(bool detached)> before_end;
};
[[noreturn]] void end_process(PeLoader* loader, uint32_t exit_code, const ProcessExitSteps& steps = {});
// Called first by end_process, on the exiting thread while every other thread still runs: the run's ending event
// (run.end for 0, game.exit with the game's frames for any other code; the app's stop machinery sets it).
void set_exit_reporter(void (*fn)(uint32_t exit_code));

} // namespace host
