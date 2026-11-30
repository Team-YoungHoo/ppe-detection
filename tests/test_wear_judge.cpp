// JDG-01~04 단위 테스트 (src/judge/Regions, WearJudge, JudgeOptions)
//
// 사용법: test_wear_judge
// 코드로 만든 사람·장비 박스로 배정 규칙과 프레임 판단을 검사함 (모델 파일 불필요)

#include "judge/Regions.h"
#include "judge/WearJudge.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

const cv::Size kFrame(640, 480);
const int kHelmet = 1, kVest = 2, kNoHelmet = 3, kNoVest = 4;

// 안전모 미검출 규칙을 켠 설정 (기본값은 꺼짐)
JudgeOptions ruleOn()
{
    JudgeOptions o;
    o.missing_helmet_as_violation = true;
    return o;
}

TrackState track(int id, float x, float y, float w = 80.0f, float h = 200.0f)
{
    TrackState t{};
    t.id = id;
    t.box = cv::Rect2f(x, y, w, h);
    t.state = TrackState::CONFIRMED;
    return t;
}

Detection gear(int class_id, float cx, float cy, float w, float h, float score = 0.8f)
{
    return { class_id, score, cv::Rect2f(cx - w / 2.0f, cy - h / 2.0f, w, h) };
}

// 사람 박스의 머리 위치에 놓인 안전모 계열 박스
Detection onHead(int class_id, const TrackState& t, float score = 0.8f)
{
    return gear(class_id, t.box.x + t.box.width / 2.0f, t.box.y + t.box.height * 0.09f, 30.0f, 30.0f, score);
}

Detection onTorso(int class_id, const TrackState& t, float score = 0.8f)
{
    return gear(class_id, t.box.x + t.box.width / 2.0f, t.box.y + t.box.height * 0.42f, 50.0f, 60.0f, score);
}

WearResult one(const TrackState& t, const std::vector<Detection>& detections,
    const JudgeOptions& options = ruleOn())
{
    const auto r = WearJudge(options).judge({ t }, detections, kFrame);
    if (r.size() != 1) return WearResult{ -1 };
    return r[0];
}

void testRegions()
{
    const JudgeOptions o;
    const cv::Rect2f head = headRegion(cv::Rect2f(100, 100, 80, 200), o);
    check(std::abs(head.y - 80.0f) < 0.01f && std::abs(head.y + head.height - 150.0f) < 0.01f,
        "head region: 10% above to 25% of a standing person");
    const cv::Rect2f wide = headRegion(cv::Rect2f(100, 100, 200, 200), o);
    check(std::abs(wide.y + wide.height - 180.0f) < 0.01f, "head region: 40% for a wide person");
    const cv::Rect2f lying = headRegion(cv::Rect2f(100, 100, 300, 200), o);
    check(std::abs(lying.y + lying.height - 300.0f) < 0.01f, "head region: whole box for a lying person");

    check(std::abs(coveredRatio({ 0, 0, 10, 10 }, { 5, 0, 10, 10 }) - 0.5f) < 1e-5f, "covered: half");
    check(coveredRatio({ 0, 0, 0, 10 }, { 0, 0, 10, 10 }) == 0.0f, "covered: zero area is 0");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(coveredRatio({ nan, 0, 10, 10 }, { 0, 0, 10, 10 }) == 0.0f, "covered: NaN is 0");

    const cv::Rect2f person(100, 100, 80, 200);
    check(headVisible(person, {}, kFrame, o), "head visible: alone");
    check(!headVisible({ 100, 0, 80, 200 }, {}, kFrame, o), "head visible: cut by the top edge");
    check(!headVisible({ -40, 100, 80, 200 }, {}, kFrame, o), "head visible: half out on the left");
    check(!headVisible({ 100, 100, 300, 200 }, {}, kFrame, o), "head visible: lying person");
    check(!headVisible(person, { { 100, 100, 80, 250 } }, kFrame, o), "head visible: hidden by a person in front");
    check(headVisible(person, { { 100, 90, 80, 150 } }, kFrame, o), "head visible: person behind does not hide");
}

void testHelmet()
{
    const TrackState t = track(1, 100, 100);
    check(one(t, { onHead(kHelmet, t) }).helmet == Wear::WEARING, "helmet only: WEARING");
    check(one(t, { onHead(kNoHelmet, t) }).helmet == Wear::NOT_WEARING, "no-helmet only: NOT_WEARING");
    check(one(t, { onHead(kHelmet, t, 0.9f), onHead(kNoHelmet, t, 0.6f) }).helmet == Wear::WEARING,
        "both: helmet score is higher");
    check(one(t, { onHead(kHelmet, t, 0.5f), onHead(kNoHelmet, t, 0.6f) }).helmet == Wear::NOT_WEARING,
        "both: no-helmet score is higher");

    // 새 규칙: 머리가 보이는데 안전모가 없으면 미착용
    check(one(t, {}).helmet == Wear::NOT_WEARING, "missing helmet: NOT_WEARING");
    check(one(t, { gear(kHelmet, 140, 220, 30, 30) }).helmet == Wear::NOT_WEARING,
        "helmet held in hand: NOT_WEARING");
    const JudgeOptions off;
    check(one(t, {}, off).helmet == Wear::UNKNOWN, "missing helmet rule is off by default: UNKNOWN");
    check(one(t, { onHead(kNoHelmet, t) }, off).helmet == Wear::NOT_WEARING
        && one(t, { onHead(kHelmet, t) }, off).helmet == Wear::WEARING, "rule off: detected boxes are still used");

    // 머리를 볼 수 없으면 미착용으로 보지 않음
    check(one(track(1, 100, 0), {}).helmet == Wear::UNKNOWN, "head cut by the top edge: UNKNOWN");
    const TrackState cut = track(1, 100, 0);
    check(one(cut, { onHead(kHelmet, cut) }).helmet == Wear::WEARING, "head at the edge but helmet found: WEARING");
    check(one(track(1, 100, 100, 260, 200), {}).helmet == Wear::UNKNOWN, "lying person: UNKNOWN");

    // 사람 박스 위로 튀어나온 안전모
    check(one(t, { gear(kHelmet, 140, 95, 30, 30) }).helmet == Wear::WEARING, "helmet above the box: WEARING");
}

void testVest()
{
    const TrackState t = track(1, 100, 100);
    check(one(t, { onTorso(kVest, t) }).vest == Wear::WEARING, "vest only: WEARING");
    check(one(t, { onTorso(kNoVest, t) }).vest == Wear::NOT_WEARING, "no-vest only: NOT_WEARING");
    check(one(t, { onTorso(kVest, t, 0.4f), onTorso(kNoVest, t, 0.7f) }).vest == Wear::NOT_WEARING,
        "vest both: higher score");
    check(one(t, {}).vest == Wear::UNKNOWN, "missing vest: UNKNOWN");
    check(one(t, { gear(0, 140, 180, 50, 60) }).vest == Wear::UNKNOWN, "person box is not gear");
}

void testPersonRules()
{
    const TrackState small = track(1, 100, 100, 30, 79);
    check(one(small, { onHead(kNoHelmet, small) }).helmet == Wear::UNKNOWN, "person shorter than 80px: UNKNOWN");
    const TrackState out = track(1, -30, 100);
    check(one(out, { onTorso(kNoVest, out) }).vest == Wear::UNKNOWN, "person 37% out of frame: UNKNOWN");

    TrackState lost = track(1, 100, 100);
    lost.state = TrackState::LOST;
    TrackState tentative = track(2, 300, 100);
    tentative.state = TrackState::TENTATIVE;
    check(WearJudge().judge({ lost, tentative }, {}, kFrame).empty(), "LOST and TENTATIVE have no result");
    check(WearJudge().judge({}, { onHead(kHelmet, lost) }, kFrame).empty(), "no tracks: no result");
}

void testAssignment()
{
    const TrackState a = track(1, 100, 100), b = track(2, 300, 100);
    auto r = WearJudge().judge({ a, b }, { onHead(kHelmet, a), onHead(kNoHelmet, b) }, kFrame);
    check(r.size() == 2 && r[0].helmet == Wear::WEARING && r[1].helmet == Wear::NOT_WEARING,
        "two people: each gets own box");

    // 나란히 겹친 두 사람: 조끼가 두 박스에 모두 들어가면 중심이 가까운 사람에게 감
    const TrackState c = track(1, 100, 100, 100, 200), d = track(2, 150, 100, 100, 200);
    r = WearJudge().judge({ c, d }, { gear(kNoVest, 180, 184, 30, 50) }, kFrame);
    check(r[0].vest == Wear::UNKNOWN && r[1].vest == Wear::NOT_WEARING, "tie: nearer torso wins");

    // 겹친 사람에게 헬멧이 배정되면 다른 사람은 미착용이 아니라 UNKNOWN
    // (d를 뒷사람으로 두어 가려짐 조건이 아니라 다툰 박스 조건만 검사함)
    const TrackState behind = track(2, 150, 100, 100, 190);
    r = WearJudge(ruleOn()).judge({ c, behind }, { gear(kHelmet, 185, 118, 30, 30) }, kFrame);
    check(r[1].helmet == Wear::WEARING && r[0].helmet == Wear::UNKNOWN, "contested helmet: other is UNKNOWN");
    // TENTATIVE인 사람의 no-helmet을 옆 사람이 가져가면 안 됨
    TrackState e = d;
    e.state = TrackState::TENTATIVE;
    r = WearJudge().judge({ c, e }, { gear(kNoHelmet, 185, 118, 30, 30, 0.95f), onHead(kHelmet, c, 0.6f) }, kFrame);
    check(r.size() == 1 && r[0].helmet == Wear::WEARING, "TENTATIVE keeps its own box");
}

void testValidate()
{
    std::string error;
    check(JudgeOptions().validate(error), "options: defaults are valid");
    JudgeOptions o;
    o.window_frames = 7;
    check(!o.validate(error), "options: window 7 with min_valid 8 is rejected");
    o.min_valid = 4;
    check(o.validate(error), "options: window 7 with min_valid 4");
    o = JudgeOptions();
    o.exit_ratio = 0.8;
    check(!o.validate(error), "options: exit_ratio above enter_ratio is rejected");
    o = JudgeOptions();
    o.assign_overlap = std::numeric_limits<float>::quiet_NaN();
    check(!o.validate(error), "options: NaN is rejected");
    o = JudgeOptions();
    o.persist_sec = -1.0;
    check(!o.validate(error), "options: negative persist_sec is rejected");
}

}  // namespace 끝

int main()
{
    testRegions();
    testHelmet();
    testVest();
    testPersonRules();
    testAssignment();
    testValidate();
    std::cout << (g_failed == 0 ? "\nALL PASSED\n" : "\nFAILED: " + std::to_string(g_failed) + "\n");
    return g_failed == 0 ? 0 : 1;
}
