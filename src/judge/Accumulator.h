// JDG-05 다중 프레임 누적 판단
//
// 최근 window_frames개 결과를 모아 미착용 비율을 구함
// 작업자마다, 안전모·조끼마다 하나씩 만들어 씀

#pragma once

#include "common/Types.h"

#include <deque>
#include <optional>

class Accumulator {
public:
    Accumulator(int window_frames, int min_valid) : window_(window_frames), min_valid_(min_valid) {}

    void push(Wear result);

    // NOT_WEARING / (WEARING + NOT_WEARING). UNKNOWN은 비율 계산에서 뺌
    // 유효한 프레임이 min_valid보다 적으면 값 없음(UNKNOWN)
    std::optional<double> notWearingRatio() const;

private:
    int window_;
    int min_valid_;
    std::deque<Wear> recent_;
};
