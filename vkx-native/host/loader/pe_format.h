#pragma once

#include <cstdint>

namespace host::pe {

inline constexpr uint16_t kDosMagic = 0x5A4Du;        // "MZ"
inline constexpr uint32_t kPeSignature = 0x00004550u; // "PE\0\0"
inline constexpr uint16_t kMachineX64 = 0x8664u;
inline constexpr uint16_t kPe32PlusMagic = 0x020Bu;

inline constexpr uint16_t kCharDll = 0x2000u;

inline constexpr unsigned kDataDirExport = 0;
inline constexpr unsigned kDataDirImport = 1;
inline constexpr unsigned kDataDirException = 3;
inline constexpr unsigned kDataDirBaseReloc = 5;
inline constexpr unsigned kDataDirTls = 9;
inline constexpr unsigned kDataDirDelayImport = 13;

inline constexpr uint16_t kRelocAbsolute = 0;
inline constexpr uint16_t kRelocHighLow = 3;
inline constexpr uint16_t kRelocDir64 = 10;

inline constexpr uint64_t kImportByOrdinalFlag = 1ULL << 63;

inline constexpr uint32_t kSecExec = 0x20000000u;
inline constexpr uint32_t kSecRead = 0x40000000u;
inline constexpr uint32_t kSecWrite = 0x80000000u;

#pragma pack(push, 1)

struct DosHeader {
    uint16_t magic;
    uint8_t reserved[58];
    int32_t pe_offset;
};

struct CoffHeader {
    uint16_t machine;
    uint16_t num_sections;
    uint32_t timestamp;
    uint32_t symtab_offset;
    uint32_t num_symbols;
    uint16_t opt_header_size;
    uint16_t characteristics;
};

struct DataDir {
    uint32_t rva;
    uint32_t size;
};

struct OptionalHeader64 {
    uint16_t magic;
    uint8_t linker_major;
    uint8_t linker_minor;
    uint32_t code_size;
    uint32_t init_data_size;
    uint32_t uninit_data_size;
    uint32_t entry_rva;
    uint32_t code_base;
    uint64_t image_base;
    uint32_t section_align;
    uint32_t file_align;
    uint16_t os_major;
    uint16_t os_minor;
    uint16_t image_major;
    uint16_t image_minor;
    uint16_t subsys_major;
    uint16_t subsys_minor;
    uint32_t win32_version;
    uint32_t image_size;
    uint32_t headers_size;
    uint32_t checksum;
    uint16_t subsystem;
    uint16_t dll_characteristics;
    uint64_t stack_reserve;
    uint64_t stack_commit;
    uint64_t heap_reserve;
    uint64_t heap_commit;
    uint32_t loader_flags;
    uint32_t num_data_dirs;
    DataDir data_dirs[16];
};

struct PeHeaders64 {
    uint32_t signature;
    CoffHeader coff;
    OptionalHeader64 opt;
};

struct SectionHeader {
    char name[8];
    uint32_t virtual_size;
    uint32_t virtual_address;
    uint32_t raw_size;
    uint32_t raw_offset;
    uint32_t reloc_offset;
    uint32_t linenum_offset;
    uint16_t reloc_count;
    uint16_t linenum_count;
    uint32_t characteristics;
};

struct ExportDir {
    uint32_t characteristics;
    uint32_t timestamp;
    uint16_t major_version;
    uint16_t minor_version;
    uint32_t name_rva;
    uint32_t ordinal_base;
    uint32_t num_functions;
    uint32_t num_names;
    uint32_t functions_rva;
    uint32_t names_rva;
    uint32_t ordinals_rva;
};

struct ImportDesc {
    uint32_t ilt_rva;
    uint32_t timestamp;
    uint32_t forwarder_chain;
    uint32_t name_rva;
    uint32_t iat_rva;
};

struct DelayImportDesc {
    uint32_t attributes; // bit 0 == 1 means RVAs
    uint32_t name_rva;
    uint32_t module_handle_rva;
    uint32_t iat_rva;
    uint32_t int_rva;
    uint32_t bound_iat_rva;
    uint32_t unload_iat_rva;
    uint32_t timestamp;
};

struct RelocBlock {
    uint32_t page_rva;
    uint32_t block_size;
};

// IMAGE_RUNTIME_FUNCTION_ENTRY (x64 exception directory, sorted by begin_rva).
struct RuntimeFunction {
    uint32_t begin_rva;
    uint32_t end_rva;
    uint32_t unwind_rva;
};
static_assert(sizeof(RuntimeFunction) == 12);

struct TlsDir64 {
    uint64_t raw_start_va;
    uint64_t raw_end_va;
    uint64_t index_va;
    uint64_t callbacks_va;
    uint32_t zero_fill_size;
    uint32_t characteristics;
};

#pragma pack(pop)

static_assert(sizeof(DosHeader) == 64);
static_assert(sizeof(CoffHeader) == 20);
static_assert(sizeof(OptionalHeader64) == 240);
static_assert(sizeof(PeHeaders64) == 264);
static_assert(sizeof(SectionHeader) == 40);
static_assert(sizeof(ExportDir) == 40);
static_assert(sizeof(ImportDesc) == 20);
static_assert(sizeof(DelayImportDesc) == 32);
static_assert(sizeof(RelocBlock) == 8);
static_assert(sizeof(TlsDir64) == 40);

} // namespace host::pe
