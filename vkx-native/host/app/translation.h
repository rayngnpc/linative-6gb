#pragma once

// The translator as the graphics layer's translation provider (gfx/translation_provider.h), registered at start in
// game runs and in --prebuild. It passes the device's measured denormal flushing to the translator and refuses, by
// name, a translation that needs what the device lacks. The build switch VKX_WITH_TRANSLATOR (CMakeLists.txt, on by
// default) can leave it out; then no provider is registered and every program has no translation.

#include <cstdint>
#include <string>

#include "gfx/translation_provider.h"
#include "host_config.h"

namespace host::gfx {
struct DiagConfig;
}

namespace host::app {

// Registers the provider (when this build has the translator) with everything a translation depends on besides the
// program and the device (host_config.h TranslatorConfig); returns the run log's line ("[translator] ...").
// The loop guard (TranslatorConfig::loop_guard, --loop-guard, off by default): every translation gets the translator's
// loop guard (Input::loop_guard_faults): a loop that never ends becomes a named stop (gfx/range_table.h). It costs a
// counter and a compare on every loop iteration: a loop of 3 vector instructions runs 4.3x as long on the Radeon and
// 1.3 to 1.5x on the RTX 5080, one of 9 1.25x and 1.1x (gfx/tests/test_loop_guard.cpp, loop_guard_cost).
// Sampler faults (--sampler-faults, off by default): Input::unwritten_sampler_faults, a sample through a sampler
// descriptor the layer never wrote becomes a named stop instead of the heap's magenta sampler 0; a compare and a branch
// on every sample through a sampler loaded from memory, the game's commonest sample.
// Every field is part of the provider's identity and version below: a prebuild made with one configuration is warm
// only for runs made with the same one.
std::string register_translation_provider(const TranslatorConfig& cfg = {});
const TranslatorConfig& translation_config();
// Native ray queries as translations get them: requested, and (once a device exists) negotiated by it. The prebuild's
// record and shipped-list files are chosen by it.
bool translation_native_rt_effective();
bool translation_provider_registered();
// What this build translates with, for the prebuild record ("none", or "xlat-<version>").
// A run-log line per program the game asks for, the first time (a game run; the prebuild prints its own rows).
void log_programs_asked();
// DIAGNOSIS ONLY (--pass-over-programs FILE: one hex program hash per line): those programs are refused as if the
// translator had refused them. Returns "" or why the file could not be read.
std::string pass_over_programs(const std::string& path);
size_t programs_passed_over();
// The identity a prebuild record is keyed on: "xlat-<kVersion>-<digest>" and a tag for each setting away from its
// default (-lg loop guard, -sf sampler faults, -awl, -fm<N>, -ov-<digest>), plus -rt while
// native ray queries are effective. Made from translation_config() alone.
std::string translation_provider_identity();
// The numeric version keyed into PipelineBinaryStore's aliases: the translator's digest and kVersion with every
// TranslatorConfig field except native_rt and xlat_fast_math folded in (host::gfx::start folds
// those and probed hardware extensions such as raw_access_chains and subgroup_partitioned from device state via
// effective_translator_version).
uint64_t translation_provider_version();
uint64_t translation_base_provider_version();
// The shader overrides register_translation_provider loaded (TranslatorConfig::shader_override_dir, its pack opened
// once) into `diag`: the scope and per-stage digests the graphics layer keys and certifies by. The one load a run
// needs; a caller never reads the override directory again for them.
void apply_translation_overrides(gfx::DiagConfig& diag);
// Why the provider gave no translation for this program, or "" when it was not asked for it or translated it: the
// translator's refusal (reason, offset, instruction, then every operation of the program without a lowering, after
// "; missing: "), or the names the device lacks. Without the translator: that this build has none.
std::string translation_refusal(uint64_t program_hash);
// Emits one summary `shader.translation_refused` event (count, first few identities, and `translation_refused.tsv` in
// the run folder) if any programs were refused in this run. Idempotent per run.
void flush_translation_refusals_summary();
// The interface words a provided program reads (ProgramTranslation::input_words; dead-export pruning keeps only the
// vertex outputs a pixel program's words name): the translation's own, or, for a program replaced from
// shader_override_dir, every word, since the replacement may read a varying the program it replaced did not.
gfx::InterfaceWords provided_input_words(const gfx::InterfaceWords& translated, bool overridden);

// Prepare (shipped_fill): while one made with `pair` is alive on this thread, a pixel translation the provider makes
// without the quad sample mask also makes its quad-sample-mask sibling from the same front end
// (xlat::Translator::translate_qsm_pair: byte for byte what the sibling's own translation makes) and keeps it in the
// provider's cache for the build that asks for it next. Only for a sibling the caller will build (not in the store).
// VKX_QSM_PAIR=0 turns it off (each translation on its own).
class QsmPairScope {
  public:
    explicit QsmPairScope(bool pair) noexcept;
    ~QsmPairScope();
    QsmPairScope(const QsmPairScope&) = delete;
    QsmPairScope& operator=(const QsmPairScope&) = delete;

  private:
    bool prev_;
};
// [0] pairs made, [1] siblings kept, [2] verified identical, [3] verified different (VKX_QSM_PAIR_VERIFY=1: each pair
// also translates both inputs on their own and compares every field).
void qsm_pair_stats(uint64_t out[4]) noexcept;

} // namespace host::app
