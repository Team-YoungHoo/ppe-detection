// JDG-07 착용 판단 방식 인터페이스
//
// 판단 방식을 바꿔도(예: 키포인트) 누적·상태 머신이 영향받지 않도록 이 틀 뒤에 숨김

#pragma once

#include "common/Types.h"

#include <opencv2/core.hpp>

#include <vector>

// 한 작업자의 한 프레임 판단 결과
struct WearResult {
    int track_id = 0;
    Wear helmet = Wear::UNKNOWN;
    Wear vest = Wear::UNKNOWN;
};

class IWearJudge {
public:
    virtual ~IWearJudge() = default;

    // 이번 프레임에 탐지된 CONFIRMED 트랙마다 결과를 하나씩 반환함 (LOST·TENTATIVE는 결과 없음)
    // 장비 박스 하나는 한 사람에게만 배정해야 하므로 모든 트랙을 한 번에 받음
    virtual std::vector<WearResult> judge(const std::vector<TrackState>& tracks,
        const std::vector<Detection>& detections, const cv::Size& frame) const = 0;
};
