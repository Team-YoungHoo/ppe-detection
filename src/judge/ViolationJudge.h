// JDG-03~06을 묶어 트랙별 상태를 보관함. Pipeline은 이 클래스만 씀
//
// 프레임 판단(IWearJudge) -> 누적(Accumulator) -> 상태 머신(ViolationFsm)

#pragma once

#include "judge/Accumulator.h"
#include "judge/IWearJudge.h"
#include "judge/JudgeOptions.h"
#include "judge/ViolationFsm.h"

#include <map>
#include <memory>
#include <optional>
#include <vector>

struct JudgeOutput {
    std::vector<WearResult> frame;   // 이번 프레임 판단
    std::vector<TrackJudge> tracks;  // 화면에 그릴 트랙별 상태 (UI-02). CONFIRMED·LOST 트랙만
    std::vector<AlertEvent> alerts;  // 이번 프레임에 새로 발생한 경고 (ALM)
};

class ViolationJudge {
public:
    explicit ViolationJudge(const JudgeOptions& options = JudgeOptions());

    // 판단 방식을 바꿔 끼울 때 씀
    ViolationJudge(const JudgeOptions& options, std::unique_ptr<IWearJudge> wear_judge);

    JudgeOutput update(const std::vector<TrackState>& tracks, const std::vector<Detection>& detections,
        const cv::Size& frame, int frame_idx, double time_sec);

    // 탐지에 실패해 건너뛴 프레임. 이 시간이 미착용 지속 시간에 더해지지 않게 함
    void skipFrame(double time_sec);

private:
    struct Item {
        Accumulator accumulator;
        ViolationFsm fsm;
        std::optional<double> ratio;
    };
    struct Worker {
        Item helmet;
        Item vest;
    };

    Item makeItem() const;

    JudgeOptions options_;
    std::unique_ptr<IWearJudge> wear_judge_;
    std::map<int, Worker> workers_;
    int next_event_id_ = 1;
};
