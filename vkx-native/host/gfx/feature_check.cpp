#include "gfx/feature_check.h"

#include "diag/diag.h"

namespace host::gfx {

const char* feature_name(Feature f) noexcept {
    switch (f) {
    case Feature::DlssSr:
        return "dlss_sr";
    case Feature::DlssRr:
        return "dlss_rr";
    case Feature::DlssFg:
        return "dlss_fg";
    case Feature::DlssNr:
        return "dlss_nr";
    case Feature::Reflex:
        return "reflex";
    }
    return "?";
}

const char* feature_failure_name(FeatureFailure r) noexcept {
    return r == FeatureFailure::NeverRan ? "never_ran" : "low_share";
}

namespace {

void judge(Feature f, const FeatureUse& u, bool share_rule, std::vector<FeatureVerdict>& out) {
    if (!u.requested || u.eligible == 0)
        return;
    if (u.ran == 0) {
        out.push_back({f, FeatureFailure::NeverRan, u.eligible, u.ran});
        return;
    }
    if (share_rule && u.eligible >= kFeatureMinEligibleForShare &&
        static_cast<double>(u.ran) < kFeatureMinRanShare * static_cast<double>(u.eligible))
        out.push_back({f, FeatureFailure::LowShare, u.eligible, u.ran});
}

// A feature whose chances come from one of our hooks: no chance at all over a rendered world means the hook never
// fired, which is the feature not running.
void judge_hooked(Feature f, const FeatureUse& u, uint64_t world_frames, std::vector<FeatureVerdict>& out) {
    if (u.requested && u.eligible == 0 && world_frames >= kFeatureMinWorldFrames)
        out.push_back({f, FeatureFailure::NeverRan, 0, u.ran});
    else
        judge(f, u, true, out);
}

} // namespace

std::vector<FeatureVerdict> check_features(const FeatureRunInputs& in) {
    std::vector<FeatureVerdict> out;
    judge_hooked(Feature::DlssSr, in.sr, in.world_frames, out);
    judge(Feature::DlssRr, in.rr, true, out);
    judge(Feature::DlssFg, in.fg, true, out);
    judge_hooked(Feature::DlssNr, in.nr, in.world_frames, out);
    judge(Feature::Reflex, in.reflex, false, out);
    return out;
}

size_t report_feature_verdicts(const std::vector<FeatureVerdict>& verdicts, const FeatureRunInputs& in) {
    for (const FeatureVerdict& v : verdicts) {
        const double share = v.eligible ? static_cast<double>(v.ran) / static_cast<double>(v.eligible) : 0.0;
        DIAG_ALWAYS(gpu_feature_not_running, "feature=%s reason=%s eligible=%llu ran=%llu share=%.3f world=%llu",
                    feature_name(v.feature), feature_failure_name(v.reason),
                    static_cast<unsigned long long>(v.eligible), static_cast<unsigned long long>(v.ran), share,
                    static_cast<unsigned long long>(in.world_frames));
    }
    return verdicts.size();
}

} // namespace host::gfx
