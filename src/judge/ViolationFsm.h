// JDG-06 미착용 지속 판정 상태 머신
//
// OK --비율 >= enter_ratio--> SUSPECT --persist_sec 지속--> VIOLATION (이때 한 번만 true 반환)
// SUSPECT --비율 < enter_ratio--> OK
// VIOLATION --비율 <= exit_ratio가 recover_sec 지속--> OK
//
// 시작 시각과의 차이가 아니라 판단이 있었던 시간만 더함
// (가려져 있던 시간이 미착용 지속 시간에 들어가면 다시 나타나자마자 경고가 나가기 때문)

#pragma once

#include "judge/JudgeOptions.h"

#include <optional>

class ViolationFsm {
public:
    enum class State { OK, SUSPECT, VIOLATION };

    explicit ViolationFsm(const JudgeOptions& options) : options_(options) {}

    // ratio가 없으면(누적 UNKNOWN 또는 LOST) 상태를 유지하고 타이머를 멈춤
    // 새로 VIOLATION이 된 프레임에서만 true
    bool update(const std::optional<double>& ratio, double time_sec);

    State state() const { return state_; }

private:
    JudgeOptions options_;
    State state_ = State::OK;
    double timer_ = 0.0;
    std::optional<double> last_time_;
    bool recovering_ = false;
};
