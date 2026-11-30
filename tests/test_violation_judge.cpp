// JDG-05, 06 단위 테스트 (src/judge/Accumulator, ViolationFsm, ViolationJudge)
//
// 사용법: test_violation_judge
// 가짜 판단 결과로 누적, 상태 전이, 경고 횟수를 검사함 (모델 파일 불필요)

#include "judge/ViolationJudge.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

using State = ViolationFsm::State;
const Wear W = Wear::WEARING, N = Wear::NOT_WEARING, U = Wear::UNKNOWN;
const cv::Size kFrame(640, 480);
const double kDt = 0.1;  // 10 FPS

// 정해 준 결과를 그대로 돌려주는 가짜 판단기 (LOST는 실제 판단기처럼 결과 없음)
class FakeJudge : public IWearJudge {
public:
    FakeJudge(const Wear* helmet, const Wear* vest) : helmet_(helmet), vest_(vest) {}

    std::vector<WearResult> judge(const std::vector<TrackState>& tracks, const std::vector<Detection>&,
        const cv::Size&) const override
    {
        std::vector<WearResult> out;
        for (const TrackState& t : tracks) {
            if (t.state == TrackState::CONFIRMED) out.push_back({ t.id, *helmet_, *vest_ });
        }
        return out;
    }

private:
    const Wear* helmet_;
    const Wear* vest_;
};

struct Scene {
    Wear helmet = W;
    Wear vest = W;
    ViolationJudge judge;
    int frame = 0;
    int alerts = 0;
    JudgeOutput last;

    explicit Scene(const JudgeOptions& o = JudgeOptions())
        : judge(o, std::make_unique<FakeJudge>(&helmet, &vest))
    {
    }

    // n프레임 동안 같은 상황을 넣고 그 사이에 난 경고 수를 반환함
    int run(int n, bool lost = false, int id = 1)
    {
        int count = 0;
        for (int i = 0; i < n; ++i, ++frame) {
            TrackState t{};
            t.id = id;
            t.box = cv::Rect2f(100, 100, 80, 200);
            t.state = lost ? TrackState::LOST : TrackState::CONFIRMED;
            last = judge.update({ t }, {}, kFrame, frame, frame * kDt);
            count += static_cast<int>(last.alerts.size());
        }
        alerts += count;
        return count;
    }
};

void testAccumulator()
{
    Accumulator a(15, 8);
    check(!a.notWearingRatio(), "accumulator: empty is UNKNOWN");
    for (int i = 0; i < 7; ++i) a.push(N);
    check(!a.notWearingRatio(), "accumulator: 7 valid frames are not enough");
    a.push(N);
    check(a.notWearingRatio() && *a.notWearingRatio() == 1.0, "accumulator: 8 valid frames");
    for (int i = 0; i < 7; ++i) a.push(U);
    check(a.notWearingRatio() && *a.notWearingRatio() == 1.0, "accumulator: UNKNOWN is not counted");
    a.push(U);
    check(!a.notWearingRatio(), "accumulator: old frames leave the window");

    Accumulator b(15, 8);
    for (int i = 0; i < 15; ++i) b.push(i < 3 ? N : W);
    check(std::abs(*b.notWearingRatio() - 0.2) < 1e-9, "accumulator: 3 of 15 is 0.2");
}

void testFsm()
{
    const JudgeOptions o;
    ViolationFsm f(o);
    check(!f.update(0.69, 0.0) && f.state() == State::OK, "fsm: below enter_ratio stays OK");
    check(!f.update(0.7, 0.1) && f.state() == State::SUSPECT, "fsm: enter_ratio goes SUSPECT");
    check(!f.update(0.6, 0.2) && f.state() == State::OK, "fsm: SUSPECT goes back to OK");

    ViolationFsm g(o);
    int fired = 0, fired_at = -1;
    for (int i = 0; i <= 60; ++i) {
        if (g.update(1.0, i * kDt)) { ++fired; fired_at = i; }
    }
    check(fired == 1 && fired_at == 30, "fsm: one alert exactly at 3.0 s");
    check(!g.update(0.5, 6.1) && g.state() == State::VIOLATION, "fsm: between exit and enter stays VIOLATION");
    for (int i = 0; i < 10; ++i) g.update(0.3, 6.2 + i * kDt);
    check(g.state() == State::VIOLATION, "fsm: 0.9 s of recovery is not enough");
    g.update(0.3, 7.2);
    check(g.state() == State::OK, "fsm: recovers after 1.0 s");

    ViolationFsm h(o);
    for (int i = 0; i < 20; ++i) h.update(1.0, i * kDt);
    for (int i = 20; i < 70; ++i) h.update(std::nullopt, i * kDt);
    check(h.state() == State::SUSPECT, "fsm: UNKNOWN keeps the state");
    check(!h.update(1.0, 7.0), "fsm: 5 s of UNKNOWN is not added to the timer");

    ViolationFsm r(o);
    r.update(1.0, 5.0);
    check(!r.update(1.0, 1.0) && !r.update(1.0, 1.0) && r.state() == State::SUSPECT,
        "fsm: time going back does not add");

    JudgeOptions now;
    now.persist_sec = 0.0;
    ViolationFsm z(now);
    check(z.update(1.0, 0.0), "fsm: persist_sec 0 fires at once");
}

void testScenarios()
{
    Scene ts1;
    check(ts1.run(300) == 0 && ts1.last.tracks[0].helmet == JudgeState::OK, "TS-01: all wearing, no alert");

    Scene ts2;
    ts2.helmet = N;
    check(ts2.run(300) == 1, "TS-02: long violation makes one alert");
    check(ts2.last.tracks[0].helmet == JudgeState::VIOLATION && ts2.last.tracks[0].vest == JudgeState::OK,
        "TS-02: helmet and vest are independent");
    ts2.helmet = W;
    check(ts2.run(40) == 0 && ts2.last.tracks[0].helmet == JudgeState::OK, "TS-02: back to OK after wearing");
    ts2.helmet = N;
    check(ts2.run(100) == 1, "TS-02: taking it off again makes a new alert");

    // 한두 프레임 튄 값
    Scene flicker;
    int alerts = 0;
    for (int i = 0; i < 60; ++i) {
        flicker.helmet = i % 5 == 0 ? N : W;
        alerts += flicker.run(1);
    }
    check(alerts == 0, "flicker: 1 of 5 frames NOT_WEARING makes no alert");

    // 교수님 피드백: 중간에 끊기는 프레임이 있어도 이어져야 함
    Scene gaps;
    alerts = 0;
    for (int i = 0; i < 80; ++i) {
        gaps.helmet = i % 3 == 0 ? U : N;
        alerts += gaps.run(1);
    }
    check(alerts == 1, "gaps: 1 of 3 frames UNKNOWN still makes an alert");

    // TS-03: 2초 미착용 의심 -> 2.5초 가려짐 -> 다시 나타나 0.5초. 합이 3초가 안 되므로 경고 없음
    Scene ts3;
    ts3.helmet = N;
    ts3.run(7 + 20);
    check(ts3.run(25, true) == 0, "TS-03: no alert while LOST");
    check(ts3.last.tracks[0].helmet == JudgeState::SUSPECT, "TS-03: state is kept while LOST");
    check(ts3.run(5) == 0, "TS-03: hidden time is not counted");
    check(ts3.run(10) == 1, "TS-03: alert after 3 s of visible time");

    // 탐지 실패로 건너뛴 시간
    Scene skip;
    skip.helmet = N;
    skip.run(20);
    for (int i = 0; i < 50; ++i, ++skip.frame) skip.judge.skipFrame(skip.frame * kDt);
    check(skip.run(5) == 0, "skipped frames: time is not counted");
}

void testTracks()
{
    Scene s;
    check(s.run(1) == 0 && s.last.tracks[0].helmet == JudgeState::UNKNOWN, "new track: UNKNOWN");
    s.helmet = N;
    s.vest = N;
    s.run(60);
    check(s.alerts == 2, "helmet and vest alerts are separate");

    Scene ids;
    ids.helmet = N;
    ids.run(60, false, 1);
    const auto none = ids.judge.update({}, {}, kFrame, ids.frame, ids.frame * kDt);
    check(none.tracks.empty() && none.alerts.empty(), "deleted track: no state, no alert");
    ids.run(60, false, 2);
    check(ids.alerts == 2, "new id is judged from the start");

    Scene e;
    e.helmet = N;
    std::vector<AlertEvent> events;
    for (int i = 0; i < 60; ++i) {
        e.run(1);
        for (const AlertEvent& a : e.last.alerts) events.push_back(a);
    }
    check(events.size() == 1 && events[0].event_id == 1 && events[0].track_id == 1 && events[0].item == "helmet"
        && events[0].frame_idx == 37 && std::abs(events[0].time_sec - 3.7) < 1e-9 && events[0].ratio == 1.0f,
        "event: 8 frames to become valid, then 3.0 s");

    TrackState t{};
    t.id = 9;
    t.box = cv::Rect2f(100, 100, 80, 200);
    t.state = TrackState::TENTATIVE;
    JudgeOptions rule_on;
    rule_on.missing_helmet_as_violation = true;
    ViolationJudge real(rule_on);
    check(real.update({ t }, {}, kFrame, 0, 0.0).tracks.empty(), "TENTATIVE track is not judged");

    // 실제 판단기까지 연결: 머리에 안전모가 없는 사람
    t.state = TrackState::CONFIRMED;
    int alerts = 0;
    for (int i = 0; i < 60; ++i) {
        alerts += static_cast<int>(real.update({ t }, {}, kFrame, i, i * kDt).alerts.size());
    }
    check(alerts == 1, "real judge: bare head makes one helmet alert, vest stays UNKNOWN");

    JudgeOptions quick;
    quick.window_frames = 7;
    quick.min_valid = 4;
    Scene q(quick);
    q.helmet = N;
    check(q.run(40) == 1, "window 7, min_valid 4 works");
}

}  // namespace 끝

int main()
{
    testAccumulator();
    testFsm();
    testScenarios();
    testTracks();
    std::cout << (g_failed == 0 ? "\nALL PASSED\n" : "\nFAILED: " + std::to_string(g_failed) + "\n");
    return g_failed == 0 ? 0 : 1;
}
