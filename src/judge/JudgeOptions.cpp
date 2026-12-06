#include "judge/JudgeOptions.h"

#include <cmath>

namespace {

// NaN은 어떤 비교도 거짓이므로 함께 걸러짐
bool in01(double v) { return v >= 0.0 && v <= 1.0; }

}  // namespace 끝

bool JudgeOptions::validate(std::string& error) const
{
    if (!in01(head_ratio) || !in01(head_ratio_wide) || head_ratio <= 0.0f || head_ratio_wide < head_ratio
        || !in01(head_up_margin)) {
        error = "judge: head region ratios must be 0~1 and head_ratio <= head_ratio_wide";
    } else if (!(wide_aspect > 0.0f) || !(lying_aspect >= wide_aspect)) {
        error = "judge: need 0 < wide_aspect <= lying_aspect";
    } else if (!in01(assign_overlap) || assign_overlap <= 0.0f || !in01(assign_tie) || !in01(max_out_ratio)
        || !in01(edge_ratio) || !in01(occlusion_ratio)) {
        error = "judge: ratios must be 0~1 (assign_overlap > 0)";
    } else if (!(min_person_h >= 0.0f) || !std::isfinite(min_person_h)) {
        error = "judge.min_person_h must be 0 or more";
    } else if (window_frames < 1 || min_valid < 1 || min_valid > window_frames) {
        // min_valid가 window_frames보다 크면 판단이 영원히 UNKNOWN이 됨
        error = "judge: need 1 <= min_valid <= window_frames";
    } else if (!in01(enter_ratio) || !in01(exit_ratio) || enter_ratio <= exit_ratio) {
        error = "judge: need 0 <= exit_ratio < enter_ratio <= 1";
    } else if (!(persist_sec >= 0.0) || !(recover_sec >= 0.0) || !std::isfinite(persist_sec)
        || !std::isfinite(recover_sec)) {
        error = "judge: persist_sec and recover_sec must be 0 or more";
    } else {
        return true;
    }
    return false;
}
