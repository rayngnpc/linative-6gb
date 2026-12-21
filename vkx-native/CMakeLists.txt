# vkx-native: our own build of the adapted renderer, translator and host core, as one static library (libvkx.a)
# behind the C ABI in abi/include/vkx.h. Written for this tree; none of the shared tree's build files or scripts run.
# Offline: every input is in this tree or a system package.
cmake_minimum_required(VERSION 3.20)
project(vkx_native LANGUAGES C CXX ASM)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # The sources use Clang's thread-safety attributes and its ms_abi code generation.
    message(FATAL_ERROR "configure with -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "vkx-native builds for Linux x86_64 only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # linked into a Rust binary
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-march=x86-64-v3 -O2 -g -Wall -Wextra -Wthread-safety -Wno-unused-parameter
                    -Wno-missing-field-initializers -Wno-unused-function -Wno-unused-variable)
add_compile_definitions(_GLIBCXX_ASSERTIONS)

option(VKX_WERROR "treat warnings as errors" OFF)
if(VKX_WERROR)
    add_compile_options(-Werror)
endif()

set(VKX_SOURCE_REVISION "unknown" CACHE STRING "source revision string for vkx_build_info")
set(VKX_DLSS_SDK_DIR "" CACHE PATH "NVIDIA DLSS SDK (include/nvsdk_ngx_vk.h, lib/Linux_x86_64/libnvsdk_ngx.a); empty: NGX stub")

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)
find_package(ZLIB REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(SDL3 REQUIRED IMPORTED_TARGET sdl3)
pkg_check_modules(LIBZSTD REQUIRED IMPORTED_TARGET libzstd)
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(GLSLC glslc REQUIRED)

set(H ${CMAKE_CURRENT_SOURCE_DIR}/host)
set(G ${H}/gfx)
# Includes are written from host/ ("os/clock.h", "gfx/memory/gpu_memory.h"); the shim supplies win32/win32_api.h.
include_directories(${H} ${CMAKE_CURRENT_SOURCE_DIR}/shim)
# nativ64 makes the title's threads, TEBs and static TLS: the shared tree's thread gate (host/threads/guest_thread*.cpp,
# static_tls_linux.cpp) is replaced by shim/threads/guest_thread_nativ64.cpp, and the gate check reads %gs.
add_compile_definitions(VKX_NATIV64_THREADS=1)

# ---------------------------------------------------------------- host core
set(VKX_OS_SEAMS clock env fault file libc library lock mapped_file proc_info process self thread tree unwind vm wait watch)
set(VKX_OS_SOURCES ${H}/os/clock.cpp ${H}/os/thread.cpp ${H}/os/vm.cpp ${H}/os/io_ring_linux.cpp)
foreach(seam ${VKX_OS_SEAMS})
    list(APPEND VKX_OS_SOURCES ${H}/os/${seam}_linux.cpp)
endforeach()
add_library(vkx_os OBJECT ${VKX_OS_SOURCES})
target_link_libraries(vkx_os PUBLIC PkgConfig::LIBURING)

add_library(vkx_core OBJECT
    ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_mem.cpp
    ${H}/diag/diag.cpp ${H}/diag/frame_spec.cpp ${H}/diag/game_phases.cpp ${H}/diag/minidump.cpp
    ${H}/diag/timeline.cpp ${H}/diag/timeline_clock.cpp ${H}/diag/timeline_writer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shim/threads/guest_thread_nativ64.cpp
    ${H}/loader/import_registry.cpp ${H}/loader/pe_image.cpp
    ${H}/mem/xmem.cpp)
target_include_directories(vkx_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/abi ${CMAKE_CURRENT_SOURCE_DIR}/abi/include)
target_link_libraries(vkx_core PUBLIC Vulkan::Headers)

# ---------------------------------------------------------------- shader translator
set(ISA_GEN ${CMAKE_CURRENT_BINARY_DIR}/gen/isa_gen.h)
file(GLOB XLAT_LOWER_TABLES CONFIGURE_DEPENDS ${G}/translator/isa/lower/*.tsv)
list(SORT XLAT_LOWER_TABLES)
# gen_isa.py is the shared tree's table generator, reviewed and kept here as our copy: it reads the TSVs and writes
# one header, nothing else.
add_custom_command(
    OUTPUT ${ISA_GEN}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/gen
    COMMAND ${Python3_EXECUTABLE} -I ${G}/translator/isa/gen_isa.py ${G}/translator/isa/isa.tsv
            ${G}/translator/isa/lower ${ISA_GEN}
    DEPENDS ${G}/translator/isa/gen_isa.py ${G}/translator/isa/isa.tsv ${XLAT_LOWER_TABLES}
    COMMENT "isa tables")
add_custom_target(vkx_isa DEPENDS ${ISA_GEN})

file(GLOB XLAT_EMIT_SOURCES CONFIGURE_DEPENDS ${G}/translator/src/emit/*.cpp)
file(GLOB XLAT_IR_SOURCES CONFIGURE_DEPENDS ${G}/translator/src/ir/*.cpp)
list(SORT XLAT_EMIT_SOURCES)
list(SORT XLAT_IR_SOURCES)
add_library(vkx_translator OBJECT
    ${G}/translator/src/cfg.cpp ${G}/translator/src/container.cpp ${G}/translator/src/decode.cpp
    ${G}/translator/src/parts.cpp ${G}/translator/src/print.cpp ${G}/translator/src/program.cpp
    ${G}/translator/src/translate.cpp ${XLAT_EMIT_SOURCES} ${XLAT_IR_SOURCES}
    ${G}/census/spv_census.cpp) # outside the digest's inputs: diagnostic only
add_dependencies(vkx_translator vkx_isa)
target_include_directories(vkx_translator PRIVATE ${G}/translator/include ${G}/translator/src
                                                  ${CMAKE_CURRENT_BINARY_DIR}/gen)
target_link_libraries(vkx_translator PUBLIC Vulkan::Headers)

# The provider's translation core without a device (host/app/translation_offline.cpp): the census and prepare use it.
add_library(vkx_xlat_offline OBJECT ${H}/app/translation_offline.cpp)
add_dependencies(vkx_xlat_offline vkx_isa)
target_include_directories(vkx_xlat_offline PRIVATE ${G}/translator/include ${G}/translator/src
                                                    ${CMAKE_CURRENT_BINARY_DIR}/gen)

# The run's translation provider: the shared port's app/src/translation.cpp, translation_cache.cpp and the
# rt-local-shadows SPIR-V fix, with shim/app standing in for its run log and launch configuration.
# HOST_TRANSLATOR_DIGEST (build_stamp.h) is a digest of the translator's and the provider's sources, as theirs is.
file(GLOB_RECURSE VKX_XLAT_DIGEST_INPUTS CONFIGURE_DEPENDS ${G}/translator/src/*.cpp ${G}/translator/src/*.h
     ${G}/translator/include/*.h ${G}/translator/isa/*.tsv ${G}/translator/isa/lower/*.tsv)
list(APPEND VKX_XLAT_DIGEST_INPUTS ${H}/app/translation.cpp ${H}/app/translation_cache.cpp
     ${H}/app/rt_local_shadows_spirv.cpp ${H}/app/translation_kill_fences.h ${H}/gfx/subgroup_32.h)
list(SORT VKX_XLAT_DIGEST_INPUTS)
# The digest is computed at configure time, so an edit to any input must re-run the configure: without this, a
# changed translator kept the old digest and the pipeline store served translations made by the previous one.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VKX_XLAT_DIGEST_INPUTS})
set(vkx_digest_text "")
foreach(f ${VKX_XLAT_DIGEST_INPUTS})
    file(SHA256 ${f} h)
    string(APPEND vkx_digest_text "${h}\n")
endforeach()
string(SHA256 vkx_digest "${vkx_digest_text}")
string(SUBSTRING ${vkx_digest} 0 16 vkx_digest16)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gen/build_stamp.h CONTENT
     "#pragma once\n#define HOST_TRANSLATOR_DIGEST 0x${vkx_digest16}ULL\n#define HOST_TRANSLATOR_DIGEST_STR \"${vkx_digest16}\"\n")
add_library(vkx_app OBJECT ${H}/app/translation.cpp ${H}/app/translation_cache.cpp ${H}/app/rt_local_shadows_spirv.cpp
                           ${CMAKE_CURRENT_SOURCE_DIR}/shim/app/runlog.cpp)
add_dependencies(vkx_app vkx_isa)
target_include_directories(vkx_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim/app ${H}/app ${G}/translator/include
                                           ${G}/translator/src ${CMAKE_CURRENT_BINARY_DIR}/gen
                                           ${CMAKE_CURRENT_SOURCE_DIR}/abi ${CMAKE_CURRENT_SOURCE_DIR}/abi/include)
target_compile_definitions(vkx_app PRIVATE HOST_WITH_TRANSLATOR=1) # the shared CMake's VKX_WITH_TRANSLATOR switch
target_link_libraries(vkx_app PUBLIC Vulkan::Headers)

# The observation hooks (the shared port's handlers and stubs, host/app/hooks) for the patch rules vkx places through
# nativ64 (abi/vkx_hooks.cpp).
file(GLOB VKX_HOOK_SOURCES CONFIGURE_DEPENDS ${H}/app/hooks/*.cpp ${H}/app/hooks/*.S)
list(APPEND VKX_HOOK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_hooks.cpp)
list(SORT VKX_HOOK_SOURCES)
add_library(vkx_hooks OBJECT ${VKX_HOOK_SOURCES})
add_dependencies(vkx_hooks vkx_isa)
target_include_directories(vkx_hooks PRIVATE ${H}/app/hooks ${CMAKE_CURRENT_SOURCE_DIR}/shim/app ${H}/app
                                             ${G}/translator/include ${CMAKE_CURRENT_SOURCE_DIR}/abi
                                             ${CMAKE_CURRENT_SOURCE_DIR}/abi/include)
target_link_libraries(vkx_hooks PUBLIC Vulkan::Headers PkgConfig::SDL3)

# ---------------------------------------------------------------- GPU memory and descriptors
file(GLOB VKX_GFX_MEMORY_SOURCES CONFIGURE_DEPENDS ${G}/memory/*.cpp)
add_library(vkx_gfx_memory OBJECT ${VKX_GFX_MEMORY_SOURCES})
target_link_libraries(vkx_gfx_memory PUBLIC Vulkan::Headers)

add_library(vkx_gfx_desc OBJECT ${G}/desc/root_signature.cpp ${G}/desc/pipeline_desc.cpp
                                ${G}/desc/hw_descriptors.cpp ${G}/desc/hw_descriptors_formats.cpp)
target_link_libraries(vkx_gfx_desc PUBLIC Vulkan::Headers)

# ---------------------------------------------------------------- the renderer
# The layer's own GLSL programs, compiled into it as SPIR-V words: (source, output, defines).
set(VKX_GLSL
    "frame_capture_refs.comp|frame_capture_refs_comp.inc|"
    "denormal_probe.comp|denormal_probe_comp.inc|"
    "dlss_rr_unpack.comp|dlss_rr_unpack_comp.inc|"
    "dlss_rr_reactive.comp|dlss_rr_reactive_comp.inc|"
    "motion_fg.comp|motion_fg_comp.inc|"
    "fg_cut_hold.comp|fg_cut_hold_comp.inc|"
    "dlss_color_sanitize.comp|dlss_color_sanitize_comp.inc|"
    "dlss_hdr_hudless.comp|dlss_hdr_hudless_comp.inc|"
    "dlss_nr_hdr_encode.comp|dlss_nr_hdr_encode_comp.inc|"
    "dlss_nr_hdr_decode.comp|dlss_nr_hdr_decode_comp.inc|"
    "rt_local_shadow_unpack.comp|rt_local_shadow_unpack_comp.inc|"
    "rt_local_shadow_tile_scan.comp|rt_local_shadow_tile_scan_comp.inc|"
    "rt_local_shadow_resolve.comp|rt_local_shadow_resolve_comp.inc|"
    "detile.comp|detile_comp.inc|"
    "detile.comp|detile_images_comp.inc|-DTO_IMAGES"
    "detile.comp|detile_images_heap_comp.inc|-DTO_IMAGES_HEAP"
    "twin_convert.vert|twin_convert_vert.inc|"
    "twin_convert.frag|twin_convert_to_depth_frag.inc|"
    "depth_copy.frag|depth_copy_frag.inc|"
    "depth_copy.frag|depth_copy_ms_frag.inc|-DMSAA"
    "depth_upscale.frag|depth_upscale_frag.inc|"
    "depth_copy_array.vert|depth_copy_array_vert.inc|"
    "depth_copy_array.frag|depth_copy_array_frag.inc|"
    "im_depth_downsample.frag|im_depth_downsample_m0_frag.inc|-DMODE=0"
    "im_depth_downsample.frag|im_depth_downsample_m1_frag.inc|-DMODE=1"
    "im_depth_downsample.frag|im_depth_downsample_m2_frag.inc|-DMODE=2"
    "im_depth_downsample.frag|im_depth_downsample_m3_frag.inc|-DMODE=3"
    "perf_hud.vert|perf_hud_vert.inc|"
    "perf_hud.frag|perf_hud_frag.inc|"
    "ui.vert|ui_vert.inc|"
    "ui.frag|ui_frag.inc|"
    "interface_plane.vert|interface_plane_vert.inc|"
    "interface_plane.frag|interface_plane_frag.inc|"
    "rt_patch_instances.comp|rt_patch_instances_comp.inc|"
    "rt_patch_instances.comp|rt_patch_instances_check_comp.inc|-DRT_CHECK_INVARIANTS"
    "rt_unpack_rage.comp|rt_unpack_rage_comp.inc|"
    "rt_unpack_rage_coalesced.comp|rt_unpack_rage_coalesced_comp.inc|"
    "indirect_args_prep.comp|indirect_args_prep_comp.inc|"
    "indirect_batch_prep.comp|indirect_batch_prep_comp.inc|")
set(VKX_GLSL_OUT)
foreach(entry ${VKX_GLSL})
    string(REPLACE "|" ";" parts "${entry}")
    list(GET parts 0 src)
    list(GET parts 1 out)
    list(LENGTH parts n)
    set(defs)
    if(n GREATER 2)
        list(GET parts 2 defs)
    endif()
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/glsl/${out}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/glsl
        COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=num ${defs} ${G}/${src} -o ${CMAKE_CURRENT_BINARY_DIR}/glsl/${out}
        DEPENDS ${G}/${src})
    list(APPEND VKX_GLSL_OUT ${CMAKE_CURRENT_BINARY_DIR}/glsl/${out})
endforeach()
add_custom_target(vkx_glsl DEPENDS ${VKX_GLSL_OUT})

file(GLOB VKX_GFX_SOURCES CONFIGURE_DEPENDS ${G}/*.cpp ${G}/textures/*.cpp)
set(VKX_NVPERF_SDK_DIR "" CACHE PATH "Optional Nsight Perf SDK root (developer builds only)")
set(VKX_NVPERF_LIB_DIR "" CACHE PATH "Directory containing libnvperf_grfx_host.so")
if(VKX_NVPERF_SDK_DIR OR VKX_NVPERF_LIB_DIR)
    find_path(VKX_NVPERF_API nvperf_host_impl.h PATHS "${VKX_NVPERF_SDK_DIR}" PATH_SUFFIXES include API/include
              NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_path(VKX_NVPERF_UTIL NvPerfRangeProfilerVulkan.h PATHS "${VKX_NVPERF_SDK_DIR}"
              PATH_SUFFIXES include Utilities/include NvPerfUtility/include NO_DEFAULT_PATH NO_CACHE REQUIRED)
    if(NOT IS_ABSOLUTE "${VKX_NVPERF_LIB_DIR}" OR NOT EXISTS "${VKX_NVPERF_LIB_DIR}/libnvperf_grfx_host.so")
        message(FATAL_ERROR "Set VKX_NVPERF_LIB_DIR to the SDK's Linux host library directory")
    endif()
else()
    list(REMOVE_ITEM VKX_GFX_SOURCES ${G}/vk_nvperf_sdk.cpp)
endif()
add_library(vkx_gfx OBJECT ${VKX_GFX_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_gfx.cpp
    ${H}/app/shipped.cpp ${H}/app/shipped_fill.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_storage.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_hud.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_ui.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_module.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/gen-empty/builtin_shader_overrides.S
    ${CMAKE_CURRENT_SOURCE_DIR}/gen-empty/dlss_rr_spatial_bypass_overrides.S)
add_dependencies(vkx_gfx vkx_glsl vkx_isa)
target_include_directories(vkx_gfx PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/glsl ${CMAKE_CURRENT_SOURCE_DIR}/gen-empty
                                           ${G}/translator/include ${CMAKE_CURRENT_SOURCE_DIR}/abi
                                           ${CMAKE_CURRENT_SOURCE_DIR}/abi/include ${CMAKE_CURRENT_SOURCE_DIR}/shim/app
                                           ${H}/app)
target_compile_definitions(vkx_gfx PRIVATE HOST_GFX_NGX_PLATFORM="Linux_x86_64")
if(VKX_NVPERF_SDK_DIR)
    target_include_directories(vkx_gfx SYSTEM PRIVATE ${VKX_NVPERF_API} ${VKX_NVPERF_UTIL})
    target_compile_definitions(vkx_gfx PRIVATE HOST_GFX_HAVE_NVPERF=1 HOST_GFX_NVPERF_DEFAULT_DIR="${VKX_NVPERF_LIB_DIR}")
else()
    target_compile_definitions(vkx_gfx PRIVATE HOST_GFX_HAVE_NVPERF=0)
endif()
target_link_libraries(vkx_gfx PUBLIC Vulkan::Headers PkgConfig::SDL3 PkgConfig::LIBZSTD)
if(VKX_DLSS_SDK_DIR)
    target_compile_definitions(vkx_gfx PRIVATE HOST_GFX_HAVE_NGX_DLSS=1)
    target_include_directories(vkx_gfx SYSTEM PRIVATE ${VKX_DLSS_SDK_DIR}/include)
    set(VKX_NGX_NOTE ", NGX")
else()
    set(VKX_NGX_NOTE ", NGX stub")
endif()

# ---------------------------------------------------------------- the C ABI and the one archive
# Dear ImGui (third_party/imgui, MIT) for the host's interface (abi/vkx_ui.cpp), with vkx's settings.
add_library(vkx_imgui OBJECT third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp)
target_include_directories(vkx_imgui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
                                            ${CMAKE_CURRENT_SOURCE_DIR}/abi)
target_compile_definitions(vkx_imgui PUBLIC IMGUI_USER_CONFIG="vkx_imconfig.h")
set_target_properties(vkx_imgui PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_include_directories(vkx_gfx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui)
target_compile_definitions(vkx_gfx PRIVATE IMGUI_USER_CONFIG="vkx_imconfig.h")

add_library(vkx STATIC ${CMAKE_CURRENT_SOURCE_DIR}/abi/vkx_abi.cpp
    $<TARGET_OBJECTS:vkx_imgui> $<TARGET_OBJECTS:vkx_os> $<TARGET_OBJECTS:vkx_core> $<TARGET_OBJECTS:vkx_translator> $<TARGET_OBJECTS:vkx_xlat_offline>
    $<TARGET_OBJECTS:vkx_app> $<TARGET_OBJECTS:vkx_hooks>
    $<TARGET_OBJECTS:vkx_gfx_memory> $<TARGET_OBJECTS:vkx_gfx_desc> $<TARGET_OBJECTS:vkx_gfx>)
# Built by sdk/fg/build.py. Keep FG's copy of the SDK private to its
# relocatable object: its dynamic views must not use the SR registration code.
set(VKX_AMD_FG_SDK "" CACHE PATH "Optional GPUOpen SDK 2.4 Kits/FidelityFX directory")
set(VKX_FSR_COMPAT "${CMAKE_CURRENT_SOURCE_DIR}/sdk/fsr-compat" CACHE PATH "SR portability headers")
if(VKX_AMD_FG_SDK)
    find_program(VKX_FG_DXC dxc REQUIRED)
    find_program(VKX_FG_SPIRV_VAL spirv-val REQUIRED)
    set(fg_dir "${CMAKE_CURRENT_BINARY_DIR}/amd-fg")
    set(fg_obj "${fg_dir}/vkx_amd_fg.o")
    file(GLOB_RECURSE fg_inputs CONFIGURE_DEPENDS
        "${VKX_AMD_FG_SDK}/framegeneration/fsr3/internal/*" "${VKX_AMD_FG_SDK}/framegeneration/fsr3/include/*"
        "${VKX_AMD_FG_SDK}/backend/vk/ffx_vk.*" "${VKX_AMD_FG_SDK}/api/internal/*" "${VKX_AMD_FG_SDK}/api/include/*")
    add_custom_command(OUTPUT "${fg_obj}" "${fg_dir}/motion"
        COMMAND ${Python3_EXECUTABLE} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/sdk/fg/build.py
                "${VKX_AMD_FG_SDK}" "${VKX_FSR_COMPAT}" "${fg_dir}" --dxc "${VKX_FG_DXC}"
        DEPENDS ${fg_inputs} sdk/fg/build.py sdk/fg/sdk.cpp tools/fg_shaders.py tests/fidelityfx/motion.cpp
                ${G}/amd_fg.cpp ${G}/amd_fg.h ${G}/ngx_dlss.h "${VKX_FSR_COMPAT}/sdk.patch"
                "${VKX_FSR_COMPAT}/frame_bindings.inl" "${VKX_FSR_COMPAT}/recording.h" "${VKX_FSR_COMPAT}/host.h"
                "${VKX_FG_DXC}" "${VKX_FG_SPIRV_VAL}" VERBATIM)
    set_source_files_properties("${fg_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(vkx PRIVATE "${fg_obj}")
    set_source_files_properties(${G}/amd_fg.cpp PROPERTIES COMPILE_DEFINITIONS VKX_HAVE_AMD_FG=1)
    target_compile_definitions(vkx PRIVATE VKX_HAVE_AMD_FG=1)
    # FSR 3.1 upscaling (and the FSR 3.1 fallback of FSR 4 and XeSS), built by sdk/sr/build.py from the same SDK.
    # vk_fsr.cpp references its entry points strongly when it is built, so the archive member is linked.
    set(sr_dir "${CMAKE_CURRENT_BINARY_DIR}/fsr-sr")
    set(sr_obj "${sr_dir}/vkx_fsr_sr.o")
    file(GLOB_RECURSE sr_inputs CONFIGURE_DEPENDS
        "${VKX_AMD_FG_SDK}/upscalers/fsr3/*" "${VKX_AMD_FG_SDK}/upscalers/include/*"
        "${VKX_AMD_FG_SDK}/backend/vk/ffx_vk.*" "${VKX_AMD_FG_SDK}/api/internal/*" "${VKX_AMD_FG_SDK}/api/include/*")
    add_custom_command(OUTPUT "${sr_obj}"
        COMMAND ${Python3_EXECUTABLE} -I -B ${CMAKE_CURRENT_SOURCE_DIR}/sdk/sr/build.py
                "${VKX_AMD_FG_SDK}" "${VKX_FSR_COMPAT}" "${sr_dir}" --dxc "${VKX_FG_DXC}"
        DEPENDS ${sr_inputs} sdk/sr/build.py sdk/sr/sr.cpp tools/sr_shaders.py "${VKX_FSR_COMPAT}/sdk.patch"
                "${VKX_FSR_COMPAT}/frame_bindings.inl" "${VKX_FSR_COMPAT}/recording.h" "${VKX_FSR_COMPAT}/host.h"
                "${VKX_FG_DXC}" VERBATIM)
    set_source_files_properties("${sr_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(vkx PRIVATE "${sr_obj}")
    set_source_files_properties(${G}/vk_fsr.cpp PROPERTIES COMPILE_DEFINITIONS VKX_HAVE_FSR_SR=1)
endif()
# Test-only archive member, only pulled by the opt-in renderer tests.
set_source_files_properties(tests/fidelityfx/motion.cpp PROPERTIES COMPILE_DEFINITIONS VKX_TEST_XEFG=1)
target_sources(vkx_gfx PRIVATE tests/fidelityfx/motion.cpp)
target_sources(vkx_gfx PRIVATE tests/xess_dispatch.cpp)
target_include_directories(vkx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/abi/include)
# vkx_abi.cpp's vkx_translator_fingerprint: the translator's version and build_stamp.h's digest.
add_dependencies(vkx vkx_isa)
target_include_directories(vkx PRIVATE ${G}/translator/include ${CMAKE_CURRENT_BINARY_DIR}/gen)
target_compile_definitions(vkx PRIVATE VKX_SOURCE_REVISION="${VKX_SOURCE_REVISION}" VKX_NGX_NOTE="${VKX_NGX_NOTE}")
target_link_libraries(vkx PUBLIC Vulkan::Vulkan PkgConfig::SDL3 PkgConfig::LIBZSTD PkgConfig::LIBURING ZLIB::ZLIB
                                 Threads::Threads ${CMAKE_DL_LIBS})
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx PUBLIC ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()
# What a non-CMake host (nativ64-vkx's build.rs) links besides libvkx.a and the system libraries: one
# "search=<dir>" or "static=<name>" per line.
set(VKX_LINK_LINES "")
if(VKX_DLSS_SDK_DIR)
    string(APPEND VKX_LINK_LINES "search=${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64\nstatic=nvsdk_ngx\n")
endif()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vkx_link.txt CONTENT "${VKX_LINK_LINES}")

# A smoke test of the ABI, linked like nativ64 links the archive.
add_executable(vkx_abi_smoke ${CMAKE_CURRENT_SOURCE_DIR}/abi/smoke.c)
target_link_libraries(vkx_abi_smoke PRIVATE vkx)
target_include_directories(vkx_abi_smoke PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/gen) # build_stamp.h
set_target_properties(vkx_abi_smoke PROPERTIES LINKER_LANGUAGE CXX)

# A driver check, not part of the library: whether vkGetPipelineKeyKHR with a null create info keeps the callee-saved
# registers (NVIDIA 620.85.02 does not: vk_init.cpp). Uses the GPU; run by hand.
add_executable(vkx_pipeline_key_probe ${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline_key_probe.c
                                      ${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline_key_probe_call.S)
target_link_libraries(vkx_pipeline_key_probe PRIVATE Vulkan::Vulkan)

# The observation hooks without the title (binder, host functions, two stream handlers through their stubs).
add_executable(vkx_hooks_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/hooks_test.cpp)
target_include_directories(vkx_hooks_test PRIVATE ${H}/app/hooks)
target_link_libraries(vkx_hooks_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_hooks_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# Streaming pool sizing and XMem admission at boot, without a device.
# Standalone software Vulkan regression. Never submits the generated indirect records.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/descriptor_guard_test.inc
    COMMAND ${GLSLC} --target-env=vulkan1.3 -mfmt=num ${CMAKE_CURRENT_SOURCE_DIR}/tests/descriptor_guard.comp
            -o ${CMAKE_CURRENT_BINARY_DIR}/descriptor_guard_test.inc
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/descriptor_guard.comp)
add_executable(vkx_dispatch_guard_test tests/dispatch_guard_test.cpp ${CMAKE_CURRENT_BINARY_DIR}/descriptor_guard_test.inc)
add_dependencies(vkx_dispatch_guard_test vkx_glsl)
target_include_directories(vkx_dispatch_guard_test PRIVATE ${H} ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/glsl)
target_link_libraries(vkx_dispatch_guard_test PRIVATE vkx)

# f32 to f16 toward zero (the translator's pack_f16_rtz) on every Vulkan device present; llvmpipe alone with
# VK_DRIVER_FILES.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/f16_rtz_comp.inc
    COMMAND ${GLSLC} --target-env=vulkan1.1 -mfmt=num ${CMAKE_CURRENT_SOURCE_DIR}/tests/f16_rtz.comp
            -o ${CMAKE_CURRENT_BINARY_DIR}/f16_rtz_comp.inc
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/f16_rtz.comp)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/f16_rne_comp.inc
    COMMAND ${GLSLC} --target-env=vulkan1.1 -mfmt=num ${CMAKE_CURRENT_SOURCE_DIR}/tests/f16_rne.comp
            -o ${CMAKE_CURRENT_BINARY_DIR}/f16_rne_comp.inc
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/f16_rne.comp)
add_executable(vkx_f16_rtz_device_test tests/f16_rtz_device_test.cpp ${CMAKE_CURRENT_BINARY_DIR}/f16_rtz_comp.inc
                                       ${CMAKE_CURRENT_BINARY_DIR}/f16_rne_comp.inc)
target_include_directories(vkx_f16_rtz_device_test PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(vkx_f16_rtz_device_test PRIVATE Vulkan::Vulkan)
# The start-up probe's SPIR-V (gfx/denormal_probe.comp) on every Vulkan device present; llvmpipe alone with
# VK_DRIVER_FILES.
add_executable(vkx_denormal_probe_device_test tests/denormal_probe_device_test.cpp
                                              ${G}/translator/src/ir/spv_carry_guard.cpp)
add_dependencies(vkx_denormal_probe_device_test vkx_glsl)
target_include_directories(vkx_denormal_probe_device_test PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/glsl ${H}
                                                                  ${G}/translator/src/ir)
target_link_libraries(vkx_denormal_probe_device_test PRIVATE Vulkan::Vulkan)
add_executable(vkx_motion_fg_test tests/motion_fg_test.cpp)
target_include_directories(vkx_motion_fg_test PRIVATE ${H})
target_link_libraries(vkx_motion_fg_test PRIVATE vkx)
add_executable(vkx_fg_cut_hold_test tests/fg_cut_hold_test.cpp)
target_include_directories(vkx_fg_cut_hold_test PRIVATE ${H})
target_link_libraries(vkx_fg_cut_hold_test PRIVATE vkx)
# Adaptive resolution's controller and boot size, without a device.
add_executable(vkx_memory_fit_test tests/memory_fit_test.cpp)
target_include_directories(vkx_memory_fit_test PRIVATE ${H})
target_link_libraries(vkx_memory_fit_test PRIVATE vkx)
add_executable(vkx_adaptive_res_test tests/adaptive_res_test.cpp)
target_include_directories(vkx_adaptive_res_test PRIVATE ${H})
target_link_libraries(vkx_adaptive_res_test PRIVATE vkx)
# The low-latency pacer's law for queue 0 and the ledger numbers it reads, without a device.
add_executable(vkx_q0_pacer_test tests/q0_pacer_test.cpp)
target_include_directories(vkx_q0_pacer_test PRIVATE ${H})
target_link_libraries(vkx_q0_pacer_test PRIVATE vkx)
add_executable(vkx_sdk_vulkan_test tests/sdk_vulkan_test.cpp)
target_include_directories(vkx_sdk_vulkan_test PRIVATE ${H})
target_link_libraries(vkx_sdk_vulkan_test PRIVATE vkx)
add_executable(vkx_vendor_sr_test tests/vendor_sr_test.cpp)
target_include_directories(vkx_vendor_sr_test PRIVATE ${H})
target_link_libraries(vkx_vendor_sr_test PRIVATE vkx)
add_executable(vkx_present_capture_test tests/present_capture_test.cpp)
target_include_directories(vkx_present_capture_test PRIVATE ${H})
target_link_libraries(vkx_present_capture_test PRIVATE vkx)

add_executable(vkx_screenshot_test tests/screenshot_test.cpp)
target_include_directories(vkx_screenshot_test PRIVATE ${H})
target_link_libraries(vkx_screenshot_test PRIVATE vkx)

add_executable(vkx_rtx_compat_test tests/rtx_compat_test.cpp)
target_include_directories(vkx_rtx_compat_test PRIVATE ${H})
target_link_libraries(vkx_rtx_compat_test PRIVATE vkx)

add_executable(vkx_push_span_test tests/push_span_test.cpp)
target_include_directories(vkx_push_span_test PRIVATE ${H})

add_executable(vkx_prepare_stats_test tests/prepare_stats_test.cpp ${G}/prepare_stats.cpp)
target_include_directories(vkx_prepare_stats_test PRIVATE ${H})
add_executable(vkx_program_write_header_test tests/program_write_header_test.cpp)
target_include_directories(vkx_program_write_header_test PRIVATE ${H})

add_executable(vkx_code_patch_test tests/code_patch_test.cpp ${G}/translator/src/container.cpp)
target_include_directories(vkx_code_patch_test PRIVATE ${G}/translator/src)
target_link_libraries(vkx_code_patch_test PRIVATE ZLIB::ZLIB)

add_executable(vkx_qsm_pair_test tests/qsm_pair_test.cpp $<TARGET_OBJECTS:vkx_translator>
                                 $<TARGET_OBJECTS:vkx_xlat_offline>)
target_include_directories(vkx_qsm_pair_test PRIVATE ${H} ${G}/translator/include)
target_link_libraries(vkx_qsm_pair_test PRIVATE ZLIB::ZLIB Vulkan::Headers Threads::Threads)

add_executable(vkx_wsi_probe_test tests/wsi_probe_test.cpp)
target_include_directories(vkx_wsi_probe_test PRIVATE ${H})
target_link_libraries(vkx_wsi_probe_test PRIVATE Vulkan::Headers)

# The flags of a timed present (vk_present_timing.h): no nearest-refresh snap on Mesa, kept on NVIDIA. No device.
add_executable(vkx_present_timing_test tests/present_timing_test.cpp ${G}/vk_present_timing.cpp
                                       $<TARGET_OBJECTS:vkx_os>)
target_include_directories(vkx_present_timing_test PRIVATE ${H})
target_link_libraries(vkx_present_timing_test PRIVATE Vulkan::Vulkan PkgConfig::LIBURING Threads::Threads)

add_executable(vkx_texture_lod_bias_test tests/texture_lod_bias_test.cpp ${G}/texture_lod_bias.cpp)
target_include_directories(vkx_texture_lod_bias_test PRIVATE ${H})
target_link_libraries(vkx_texture_lod_bias_test PRIVATE Vulkan::Headers)

add_executable(vkx_dlss_input_dump_test tests/dlss_input_dump_test.cpp ${G}/dlss_input_dump.cpp)
target_include_directories(vkx_dlss_input_dump_test PRIVATE ${H})
target_link_libraries(vkx_dlss_input_dump_test PRIVATE ZLIB::ZLIB Vulkan::Headers)

add_executable(vkx_mv_reproject_test tests/mv_reproject_test.cpp ${G}/mv_reproject.cpp)
target_include_directories(vkx_mv_reproject_test PRIVATE ${H})

# Offline: checks an F7 pair's motion vectors by reprojection (host/gfx/mv_reproject.h). No GPU.
add_executable(vkx_mv_reproject tools/vkx_mv_reproject.cpp ${G}/mv_reproject.cpp ${G}/dlss_input_dump.cpp)
target_include_directories(vkx_mv_reproject PRIVATE ${H})
target_link_libraries(vkx_mv_reproject PRIVATE ZLIB::ZLIB Vulkan::Headers)

add_executable(vkx_ampere_fixes_test tests/ampere_fixes_test.cpp)
target_include_directories(vkx_ampere_fixes_test PRIVATE ${H})

add_executable(vkx_barrier_rules_test tests/barrier_rules_test.cpp)
target_include_directories(vkx_barrier_rules_test PRIVATE ${H})
target_link_libraries(vkx_barrier_rules_test PRIVATE Vulkan::Headers)

add_executable(vkx_alias_shadow_test tests/alias_shadow_test.cpp)
target_include_directories(vkx_alias_shadow_test PRIVATE ${H})
target_link_libraries(vkx_alias_shadow_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_alias_shadow_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

add_executable(vkx_pool_log_test tests/pool_log_test.cpp)
target_include_directories(vkx_pool_log_test PRIVATE ${H})
target_link_libraries(vkx_pool_log_test PRIVATE vkx)

add_executable(vkx_cpu_workers_test tests/cpu_workers_test.cpp)
target_include_directories(vkx_cpu_workers_test PRIVATE ${H})
target_link_libraries(vkx_cpu_workers_test PRIVATE vkx)

add_executable(vkx_memory_type_pick_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_type_pick_test.cpp)
target_include_directories(vkx_memory_type_pick_test PRIVATE ${H})
target_link_libraries(vkx_memory_type_pick_test PRIVATE Vulkan::Vulkan)

add_executable(vkx_subgroup_32_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/subgroup_32_test.cpp)
target_include_directories(vkx_subgroup_32_test PRIVATE ${H})
target_link_libraries(vkx_subgroup_32_test PRIVATE Vulkan::Vulkan)

add_executable(vkx_driver_advice_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_advice_test.cpp)
target_include_directories(vkx_driver_advice_test PRIVATE ${H})
add_executable(vkx_hardware_report_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/hardware_report_test.cpp)
target_include_directories(vkx_hardware_report_test PRIVATE ${H})
target_link_libraries(vkx_hardware_report_test PRIVATE vkx)
add_executable(vkx_ring_hazard_kind_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/ring_hazard_kind_test.cpp)
target_include_directories(vkx_ring_hazard_kind_test PRIVATE ${H})
target_link_libraries(vkx_ring_hazard_kind_test PRIVATE vkx)

# FSR 3.1 is linked and creates a context on a real device (lavapipe when present). Only with the SDK.
if(VKX_AMD_FG_SDK)
    add_executable(vkx_fsr_sr_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fsr_sr_test.cpp)
    target_include_directories(vkx_fsr_sr_test PRIVATE ${H})
    target_link_libraries(vkx_fsr_sr_test PRIVATE vkx)
    set_target_properties(vkx_fsr_sr_test PROPERTIES LINKER_LANGUAGE CXX)
endif()

add_executable(vkx_host_memory_line_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/host_memory_line_test.cpp)
target_include_directories(vkx_host_memory_line_test PRIVATE ${H})
target_link_libraries(vkx_host_memory_line_test PRIVATE vkx)

add_executable(vkx_boot_pool_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/boot_pool_test.cpp)
target_include_directories(vkx_boot_pool_test PRIVATE ${H})
target_link_libraries(vkx_boot_pool_test PRIVATE vkx)

add_executable(vkx_amdgpu_sampler_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/amdgpu_sampler_test.cpp)
target_include_directories(vkx_amdgpu_sampler_test PRIVATE ${H})
target_link_libraries(vkx_amdgpu_sampler_test PRIVATE vkx)
add_executable(vkx_amdgpu_sampler_device_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/amdgpu_sampler_device_test.cpp)
target_include_directories(vkx_amdgpu_sampler_device_test PRIVATE ${H})
target_link_libraries(vkx_amdgpu_sampler_device_test PRIVATE vkx)

# SDL backend preference without opening a window.
add_executable(vkx_hdr_wayland_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/hdr_wayland_test.cpp)
target_link_libraries(vkx_hdr_wayland_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_hdr_wayland_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# The black-screen run-log diagnostics (present_diag.h): names, skipped-present runs, the picture sample. No device.
add_executable(vkx_present_diag_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/present_diag_test.cpp)
target_include_directories(vkx_present_diag_test PRIVATE ${H})
target_link_libraries(vkx_present_diag_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_present_diag_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# The performance HUD's layouts (perf_hud.h): the levels and F9's order, the bar, every level inside the picture at
# every size. No device, and not the library: the HUD's arithmetic alone.
add_executable(vkx_perf_hud_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/perf_hud_test.cpp ${G}/perf_hud.cpp
               ${G}/perf_hud_font.cpp)
target_include_directories(vkx_perf_hud_test PRIVATE ${H} ${CMAKE_CURRENT_SOURCE_DIR}/tests)
# The HUD drawn to PNG files on the CPU, for looking at a layout change (tools/perf_hud_render.cpp). Built on request:
#   ninja vkx_perf_hud_render && ./vkx_perf_hud_render OUT_DIR
add_executable(vkx_perf_hud_render EXCLUDE_FROM_ALL ${CMAKE_CURRENT_SOURCE_DIR}/tools/perf_hud_render.cpp
               ${G}/perf_hud.cpp ${G}/perf_hud_font.cpp)
target_include_directories(vkx_perf_hud_render PRIVATE ${H} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

# ReBAR prefault (gfx/memory/rebar_prefault.h): the helper on a stand-in mapping, no device; and the device-only
# benchmark its gating rests on, built on request: ninja vkx_rebar_prefault_bench && ./vkx_rebar_prefault_bench AMD
add_executable(vkx_rebar_prefault_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/rebar_prefault_test.cpp
               ${G}/memory/rebar_prefault.cpp)
target_include_directories(vkx_rebar_prefault_test PRIVATE ${H})
target_link_libraries(vkx_rebar_prefault_test PRIVATE Vulkan::Headers)
# ArenaHeap's slab sizing and its prefault wiring against driver and card doubles: arena_heap.cpp alone, no device.
add_executable(vkx_arena_slab_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/arena_slab_test.cpp ${G}/memory/arena_heap.cpp
               ${G}/memory/rebar_prefault.cpp)
target_include_directories(vkx_arena_slab_test PRIVATE ${H})
target_link_libraries(vkx_arena_slab_test PRIVATE Vulkan::Headers)
add_executable(vkx_rebar_prefault_bench EXCLUDE_FROM_ALL ${CMAKE_CURRENT_SOURCE_DIR}/tools/rebar_prefault_bench.cpp
               ${G}/memory/rebar_prefault.cpp)
target_include_directories(vkx_rebar_prefault_bench PRIVATE ${H})
target_link_libraries(vkx_rebar_prefault_bench PRIVATE Vulkan::Vulkan)

# PresentX interface failures with test Vulkan entry points, no device.
add_executable(vkx_interface_plane_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/interface_plane_test.cpp)
target_include_directories(vkx_interface_plane_test PRIVATE ${G}/translator/include ${CMAKE_CURRENT_SOURCE_DIR}/shim/app ${H}/app)
target_link_libraries(vkx_interface_plane_test PRIVATE vkx)

# Keys held when vkx's window gets the keyboard (abi/held_at_focus.h). No window.
add_executable(vkx_window_keys_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/window_keys_test.cpp)
target_include_directories(vkx_window_keys_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/abi)

# The host's line over the game (abi/host_notice.h): duration, replacement, length limit, place. No device.
add_executable(vkx_host_notice_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/host_notice_test.cpp)
target_include_directories(vkx_host_notice_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/abi ${H})
target_link_libraries(vkx_host_notice_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_host_notice_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# The host's interface (abi/vkx_ui.cpp): draw table, input, recovery, canvases. No device.
add_executable(vkx_ui_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/ui_test.cpp)
target_include_directories(vkx_ui_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/abi ${CMAKE_CURRENT_SOURCE_DIR}/abi/include ${H})
target_link_libraries(vkx_ui_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_ui_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# The F10 settings menu's model (abi/settings_menu.h): pages, scrolling, the live generator row, saves. No window.
add_executable(vkx_settings_menu_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/settings_menu_test.cpp)
target_include_directories(vkx_settings_menu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/abi)

# The custom shaders vkx skips stay out of a loaded folder.
add_executable(vkx_custom_shader_skip_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/custom_shader_skip_test.cpp)
target_include_directories(vkx_custom_shader_skip_test PRIVATE ${H})
target_link_libraries(vkx_custom_shader_skip_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_custom_shader_skip_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# A8_UNORM render targets (issue #4): drawn, held and read back as the console does, without a device.
add_executable(vkx_a8_render_target_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/a8_render_target_test.cpp)
target_include_directories(vkx_a8_render_target_test PRIVATE ${H})
target_link_libraries(vkx_a8_render_target_test PRIVATE vkx)
if(VKX_DLSS_SDK_DIR)
    target_link_libraries(vkx_a8_render_target_test PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
endif()

# Their handler tests for the groups vkx places (tests/handlers, ported by tools/port_handler_tests.py), against the
# handlers in libvkx.
set(VKX_HT ${CMAKE_CURRENT_SOURCE_DIR}/tests/handlers)
add_executable(vkx_game_events_test ${VKX_HT}/test_game_events.cpp ${VKX_HT}/test_game_events_sink_and_arena.cpp
    ${VKX_HT}/test_game_events_descriptors.cpp ${VKX_HT}/test_game_events_checking.cpp
    ${VKX_HT}/test_game_events_slot2_demand.cpp)
add_executable(vkx_streamed_texture_hooks_test ${VKX_HT}/test_streamed_texture_hooks.cpp)
add_executable(vkx_abi_canary_test ${VKX_HT}/test_abi_canary.cpp ${VKX_HT}/test_abi_canary_trampoline.S)
set(VKX_GRAPHICS_HANDLER_TESTS rt_pool_hooks texture_readback_hooks texture_commit_hooks range_e_publish_gpu_flag
    vehicle_glass_vb_publish boot_pipeline_drain sr_spatial_filter_fullres rt_local_shadows_resolve ultrawide_layout
    video_events video_intro_skip)
set(VKX_HANDLER_TESTS vkx_game_events_test vkx_streamed_texture_hooks_test vkx_abi_canary_test)
foreach(n ${VKX_GRAPHICS_HANDLER_TESTS})
    add_executable(vkx_${n}_test ${VKX_HT}/test_${n}.cpp)
    target_compile_definitions(vkx_${n}_test PRIVATE HOST_PATCH_DIR="")
    list(APPEND VKX_HANDLER_TESTS vkx_${n}_test)
endforeach()
foreach(t ${VKX_HANDLER_TESTS})
    target_include_directories(${t} PRIVATE ${VKX_HT} ${H}/app/hooks ${H}/app ${CMAKE_CURRENT_SOURCE_DIR}/shim/app
                                            ${CMAKE_CURRENT_SOURCE_DIR}/shim/platform/storage)
    target_link_libraries(${t} PRIVATE vkx)
    if(VKX_DLSS_SDK_DIR)
        target_link_libraries(${t} PRIVATE ${VKX_DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a)
    endif()
endforeach()

# Phase 1's offline census: the title's whole shader corpus through the translator (no device, no title code).
# A developer tool: built only when libblake3 and SPIRV-Tools are installed, so the vkx archive needs neither.
pkg_check_modules(LIBBLAKE3 IMPORTED_TARGET libblake3)
pkg_check_modules(SPIRV_TOOLS IMPORTED_TARGET SPIRV-Tools)
if(LIBBLAKE3_FOUND AND SPIRV_TOOLS_FOUND)
    add_executable(vkx_census ${CMAKE_CURRENT_SOURCE_DIR}/tools/vkx_census.cpp
        $<TARGET_OBJECTS:vkx_translator> $<TARGET_OBJECTS:vkx_xlat_offline>)
    target_include_directories(vkx_census PRIVATE ${G}/translator/include ${G}/translator/src/ir)
    target_link_libraries(vkx_census PRIVATE PkgConfig::LIBBLAKE3 PkgConfig::SPIRV_TOOLS ZLIB::ZLIB Threads::Threads
                                             Vulkan::Headers)
else()
    message(STATUS "vkx_census not built: it needs libblake3 and SPIRV-Tools")
endif()
