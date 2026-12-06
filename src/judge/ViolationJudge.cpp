#include "judge/ViolationJudge.h"

#include "judge/WearJudge.h"

#include <iterator>
#include <set>
#include <utility>

namespace {

JudgeState toState(ViolationFsm::State state, const std::optional<double>& ratio)
{
    if (state == ViolationFsm::State::VIOLATION) return JudgeState::VIOLATION;
    if (state == ViolationFsm::State::SUSPECT) return JudgeState::SUSPECT;
    return ratio ? JudgeState::OK : JudgeState::UNKNOWN;
}

}  // namespace 끝

ViolationJudge::ViolationJudge(const JudgeOptions& options)
    : ViolationJudge(options, std::make_unique<WearJudge>(options))
{
}

ViolationJudge::ViolationJudge(const JudgeOptions& options, std::unique_ptr<IWearJudge> wear_judge)
    : options_(options), wear_judge_(std::move(wear_judge))
{
}

ViolationJudge::Item ViolationJudge::makeItem() const
{
    return { Accumulator(options_.window_frames, options_.min_valid), ViolationFsm(options_), std::nullopt };
}

JudgeOutput ViolationJudge::update(const std::vector<TrackState>& tracks,
    const std::vector<Detection>& detections, const cv::Size& frame, int frame_idx, double time_sec)
{
    JudgeOutput out;
    out.frame = wear_judge_->judge(tracks, detections, frame);
    std::map<int, WearResult> results;
    for (const WearResult& r : out.frame) results[r.track_id] = r;

    std::set<int> alive;
    for (const TrackState& t : tracks) {
        if (t.state == TrackState::TENTATIVE) continue;
        alive.insert(t.id);
        auto it = workers_.find(t.id);
        if (it == workers_.end()) it = workers_.emplace(t.id, Worker{ makeItem(), makeItem() }).first;
        Worker& worker = it->second;

        const auto found = results.find(t.id);
        const bool judged = found != results.end();  // LOST이면 이번 프레임 판단이 없음

        const auto step = [&](Item& item, const char* name, Wear wear) {
            if (judged) {
                item.accumulator.push(wear);
                item.ratio = item.accumulator.notWearingRatio();
            }
            // LOST 동안에는 누적 값이 남아 있어도 타이머를 멈춤
            if (item.fsm.update(judged ? item.ratio : std::nullopt, time_sec)) {
                out.alerts.push_back({ next_event_id_++, t.id, name, frame_idx, time_sec,
                    static_cast<float>(*item.ratio) });
            }
        };
        step(worker.helmet, "helmet", judged ? found->second.helmet : Wear::UNKNOWN);
        step(worker.vest, "vest", judged ? found->second.vest : Wear::UNKNOWN);

        out.tracks.push_back({ t.id, toState(worker.helmet.fsm.state(), worker.helmet.ratio),
            toState(worker.vest.fsm.state(), worker.vest.ratio) });
    }

    // 삭제된 트랙의 상태를 지움 (VIOLATION이었어도 새 경고는 만들지 않음)
    for (auto it = workers_.begin(); it != workers_.end();) {
        it = alive.count(it->first) > 0 ? std::next(it) : workers_.erase(it);
    }
    return out;
}

void ViolationJudge::skipFrame(double time_sec)
{
    for (auto& [id, worker] : workers_) {
        worker.helmet.fsm.update(std::nullopt, time_sec);
        worker.vest.fsm.update(std::nullopt, time_sec);
    }
}
