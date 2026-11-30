#include "judge/ViolationFsm.h"

namespace {
const double kTimeEps = 1e-6;  // 프레임 간격을 더할 때 생기는 소수 오차
}

bool ViolationFsm::update(const std::optional<double>& ratio, double time_sec)
{
    // 시간이 거꾸로 가거나 같으면 타이머를 늘리지 않음
    const double dt = (last_time_ && time_sec > *last_time_) ? time_sec - *last_time_ : 0.0;
    last_time_ = time_sec;
    if (!ratio) return false;

    switch (state_) {
    case State::OK:
        if (*ratio >= options_.enter_ratio) {
            state_ = State::SUSPECT;
            timer_ = 0.0;
        }
        break;
    case State::SUSPECT:
        if (*ratio < options_.enter_ratio) {
            state_ = State::OK;
            break;
        }
        timer_ += dt;
        break;
    case State::VIOLATION:
        if (*ratio > options_.exit_ratio) {
            recovering_ = false;
            break;
        }
        timer_ = recovering_ ? timer_ + dt : 0.0;
        recovering_ = true;
        if (timer_ + kTimeEps >= options_.recover_sec) {
            state_ = State::OK;
            recovering_ = false;
        }
        break;
    }

    if (state_ == State::SUSPECT && timer_ + kTimeEps >= options_.persist_sec) {
        state_ = State::VIOLATION;
        recovering_ = false;
        return true;
    }
    return false;
}
