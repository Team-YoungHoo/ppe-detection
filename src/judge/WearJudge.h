// JDG-03, 04 프레임 단위 착용 판단 (미착용 클래스 기반)
//
// 1. 장비 박스를 포함 비율이 가장 큰 사람 한 명에게 배정함 (안전모 계열은 머리 영역 안에 있어야 함)
// 2. 착용 클래스만 있으면 WEARING, 미착용 클래스만 있으면 NOT_WEARING, 둘 다면 점수가 높은 쪽
// 3. 둘 다 없으면
//    안전모: UNKNOWN. missing_helmet_as_violation을 켜면 머리가 보일 때 NOT_WEARING
//    조끼  : UNKNOWN

#pragma once

#include "judge/IWearJudge.h"
#include "judge/JudgeOptions.h"

class WearJudge : public IWearJudge {
public:
    explicit WearJudge(const JudgeOptions& options = JudgeOptions()) : options_(options) {}

    std::vector<WearResult> judge(const std::vector<TrackState>& tracks,
        const std::vector<Detection>& detections, const cv::Size& frame) const override;

private:
    JudgeOptions options_;
};
