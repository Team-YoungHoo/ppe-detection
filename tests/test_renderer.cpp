// UI-02, UI-04 단위 테스트 (src/ui/Renderer, 요약 바 포함)
//
// 사용법:
//   test_renderer   코드로 만든 프레임과 가짜 트랙으로 전체 검사 (모델 파일 불필요)

#include "ui/Renderer.h"

#include <opencv2/core.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

const cv::Vec3b kBackground(30, 30, 30);
const cv::Vec3b kGray(160, 160, 160);   // RenderOptions 기본 color_unknown
const cv::Vec3b kGreen(0, 200, 0);      // RenderOptions 기본 color_ok
const cv::Vec3b kRed(0, 0, 255);        // RenderOptions 기본 color_violation

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

cv::Mat blankFrame()
{
    return cv::Mat(240, 320, CV_8UC3, cv::Scalar(kBackground));
}

bool sameImage(const cv::Mat& a, const cv::Mat& b)
{
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0.0;
}

// 글자 배경이 그려졌는지: 네 모서리(글자 여백 자리)가 모두 배경색으로 칠해짐
// 글자 픽셀은 부드럽게 그려져 배경과 우연히 같은 색이 나올 수 있어 모서리만 봄
bool labelDrawn(const cv::Mat& image, const cv::Rect& label, const cv::Vec3b& color)
{
    const int right = label.x + label.width - 1;
    const int bottom = label.y + label.height - 1;
    return label.area() > 0 && image.at<cv::Vec3b>(label.y, label.x) == color
        && image.at<cv::Vec3b>(label.y, right) == color && image.at<cv::Vec3b>(bottom, label.x) == color
        && image.at<cv::Vec3b>(bottom, right) == color;
}

// 영역 안에서 배경과 다른 픽셀 수
int changedPixels(const cv::Mat& image, const cv::Rect& area)
{
    const cv::Rect inside = area & cv::Rect(0, 0, image.cols, image.rows);
    int count = 0;
    for (int y = inside.y; y < inside.y + inside.height; ++y) {
        for (int x = inside.x; x < inside.x + inside.width; ++x) {
            if (image.at<cv::Vec3b>(y, x) != kBackground) ++count;
        }
    }
    return count;
}

// state는 TrackState::TENTATIVE·CONFIRMED·LOST 중 하나
TrackState track(int id, decltype(TrackState::state) state, float x, float y, float w, float h)
{
    TrackState t{};
    t.id = id;
    t.state = state;
    t.box = cv::Rect2f(x, y, w, h);
    return t;
}

void testLabelText()
{
    check(workerLabel(1, JudgeState::UNKNOWN, JudgeState::UNKNOWN) == "ID 1", "label: ID 1");
    check(workerLabel(27, JudgeState::UNKNOWN, JudgeState::UNKNOWN) == "ID 27", "label: ID 27");

    // VIOLATION 항목만 붙임
    using S = JudgeState;
    check(workerLabel(3, S::VIOLATION, S::OK) == "ID 3 | No helmet", "label: helmet VIOLATION -> ID 3 | No helmet");
    check(workerLabel(3, S::UNKNOWN, S::VIOLATION) == "ID 3 | No vest", "label: vest VIOLATION -> ID 3 | No vest");
    check(workerLabel(3, S::VIOLATION, S::VIOLATION) == "ID 3 | No helmet, vest", "label: both VIOLATION -> ID 3 | No helmet, vest");
    check(workerLabel(3, S::SUSPECT, S::SUSPECT) == "ID 3" && workerLabel(3, S::OK, S::OK) == "ID 3",
        "label: SUSPECT or OK -> ID only");
}

void testLabelPosition()
{
    const RenderOptions options;
    const cv::Size frame(320, 240);
    const std::string text = workerLabel(3, JudgeState::UNKNOWN, JudgeState::UNKNOWN);

    // 일반: 박스 왼쪽 위 바깥(위쪽)에 붙음
    const cv::Rect2f box(100, 100, 60, 120);
    const cv::Rect above = workerLabelRect(box, text, frame, options);
    check(above.x == 100 && above.y + above.height == 100, "position: label sits on top of the box");
    check(above.width > 0 && above.height > 0, "position: label has a size");

    // 화면 위 끝에 붙은 박스: 박스 안쪽 위
    const cv::Rect inside = workerLabelRect(cv::Rect2f(100, 0, 60, 120), text, frame, options);
    check(inside.x == 100 && inside.y == 0, "position: box at the top edge -> label inside the box");

    // 위 공간이 글자 높이보다 조금 모자란 박스도 안쪽으로
    const cv::Rect2f near_top(100, static_cast<float>(above.height - 1), 60, 120);
    const cv::Rect near = workerLabelRect(near_top, text, frame, options);
    check(near.y == above.height - 1, "position: not enough space above -> label inside the box");

    // 위쪽이 화면 밖으로 나간 박스: 화면 위 끝(안쪽)
    const cv::Rect cut = workerLabelRect(cv::Rect2f(100, -30, 60, 120), text, frame, options);
    check(cut.y == 0, "position: box cut at the top -> label at the top of the screen");

    // 왼쪽·오른쪽 끝: 화면 안으로 맞춤
    const cv::Rect left = workerLabelRect(cv::Rect2f(-20, 100, 60, 120), text, frame, options);
    const cv::Rect right = workerLabelRect(cv::Rect2f(300, 100, 60, 120), text, frame, options);
    check(left.x == 0, "position: box cut at the left -> label starts at x 0");
    check(right.x + right.width <= frame.width, "position: box at the right edge -> label stays on screen");

    // 위반 항목이 붙어 길어진 라벨도 화면 안에 둠
    const std::string longer = workerLabel(3, JudgeState::VIOLATION, JudgeState::VIOLATION);
    const cv::Rect wide = workerLabelRect(box, longer, frame, options);
    check(wide.width > above.width, "position: violation label is wider than ID only");
    const cv::Rect wide_right = workerLabelRect(cv::Rect2f(300, 100, 20, 120), longer, frame, options);
    check(wide_right.x >= 0 && wide_right.x + wide_right.width <= frame.width,
        "position: long label at the right edge -> moved left, stays on screen");
    const cv::Size narrow(100, 240);  // 라벨보다 좁은 화면
    const cv::Rect squeezed = workerLabelRect(cv::Rect2f(50, 100, 40, 120), longer, narrow, options);
    check(squeezed.x == 0 && squeezed.width == narrow.width, "position: label wider than the screen -> x 0, screen width");

    // 글자 크기 설정(ui.font_scale)을 따름
    RenderOptions big;
    big.font_scale = 1.2;
    const cv::Rect large = workerLabelRect(box, text, frame, big);
    check(large.width > above.width && large.height > above.height, "position: font_scale makes the label bigger");
}

cv::Vec3b toPixel(const cv::Scalar& color)
{
    return cv::Vec3b(static_cast<uchar>(color[0]), static_cast<uchar>(color[1]), static_cast<uchar>(color[2]));
}

void testColorRule()
{
    const RenderOptions options;
    using S = JudgeState;
    const auto color = [&options](S helmet, S vest) { return toPixel(workerColor(helmet, vest, options)); };

    check(color(S::OK, S::OK) == kGreen, "color: OK + OK -> green");
    check(color(S::OK, S::SUSPECT) == kGray && color(S::SUSPECT, S::OK) == kGray
        && color(S::SUSPECT, S::SUSPECT) == kGray, "color: SUSPECT -> gray (not red yet, not green)");

    bool red = true;
    for (S other : { S::OK, S::SUSPECT, S::VIOLATION, S::UNKNOWN }) {
        red = red && color(S::VIOLATION, other) == kRed && color(other, S::VIOLATION) == kRed;
    }
    check(red, "color: any VIOLATION -> red (even with UNKNOWN)");

    check(color(S::OK, S::UNKNOWN) == kGray && color(S::UNKNOWN, S::OK) == kGray,
        "color: one item UNKNOWN -> gray");
    check(color(S::SUSPECT, S::UNKNOWN) == kGray && color(S::UNKNOWN, S::UNKNOWN) == kGray,
        "color: UNKNOWN without VIOLATION -> gray");

    // 점선(SUSPECT) 여부
    check(workerSuspect(S::SUSPECT, S::OK) && workerSuspect(S::OK, S::SUSPECT) && workerSuspect(S::SUSPECT, S::UNKNOWN),
        "suspect: SUSPECT without VIOLATION -> dashed");
    check(!workerSuspect(S::SUSPECT, S::VIOLATION) && !workerSuspect(S::OK, S::OK) && !workerSuspect(S::UNKNOWN, S::UNKNOWN),
        "suspect: VIOLATION, OK, UNKNOWN only -> solid");

    // 색 설정(ui.color_*)을 따름
    RenderOptions custom;
    custom.color_ok = cv::Scalar(1, 2, 3);
    check(toPixel(workerColor(S::OK, S::OK, custom)) == cv::Vec3b(1, 2, 3), "color: uses ui.color_ok setting");
}

void testOnlyConfirmed()
{
    const cv::Mat frame = blankFrame();
    const cv::Mat original = frame.clone();
    const RenderOptions options;

    const std::vector<TrackState> tracks = {
        track(1, TrackState::CONFIRMED, 20, 60, 60, 120),
        track(2, TrackState::TENTATIVE, 120, 60, 60, 120),
        track(3, TrackState::LOST, 220, 60, 60, 120),
    };
    const cv::Mat view = drawWorkers(frame, tracks, {}, options);

    check(sameImage(frame, original), "draw: input frame is not changed");
    check(view.size() == frame.size() && view.type() == frame.type(), "draw: same size and type");

    const cv::Rect label1 = workerLabelRect(tracks[0].box, workerLabel(1, JudgeState::UNKNOWN, JudgeState::UNKNOWN), frame.size(), options);
    check(labelDrawn(view, label1, kGray), "draw: CONFIRMED -> ID label drawn");
    check(changedPixels(view, cv::Rect(20, 60, 61, 121)) > 0, "draw: CONFIRMED -> box drawn");
    check(view.at<cv::Vec3b>(60 + 20, 20) == kGray, "draw: no judge result -> gray box");

    // TENTATIVE: 회색 박스만, 박스 위 글자 자리는 그대로
    check(view.at<cv::Vec3b>(60 + 20, 120) == kGray, "draw: TENTATIVE -> gray box");
    check(changedPixels(view, cv::Rect(115, 30, 70, 28)) == 0, "draw: TENTATIVE -> no ID label");
    // LOST: 박스와 글자 자리 모두 그대로
    check(changedPixels(view, cv::Rect(215, 30, 70, 160)) == 0, "draw: LOST -> nothing drawn");
}

void testJudgeColors()
{
    const cv::Mat frame = blankFrame();
    const RenderOptions options;

    const std::vector<TrackState> tracks = {
        track(1, TrackState::CONFIRMED, 20, 60, 60, 120),
        track(2, TrackState::CONFIRMED, 120, 60, 60, 120),
        track(3, TrackState::CONFIRMED, 220, 60, 60, 120),
        track(4, TrackState::TENTATIVE, 20, 200, 40, 30),
    };
    // 순서가 트랙과 달라도 track_id로 짝을 찾음. 4번(TENTATIVE)에 결과가 있어도 회색
    const std::vector<TrackJudge> judges = {
        { 3, JudgeState::OK, JudgeState::UNKNOWN },
        { 1, JudgeState::OK, JudgeState::OK },
        { 2, JudgeState::VIOLATION, JudgeState::OK },
        { 4, JudgeState::OK, JudgeState::OK },
    };
    const cv::Mat view = drawWorkers(frame, tracks, judges, options);

    check(view.at<cv::Vec3b>(60 + 20, 20) == kGreen, "judge: OK + OK -> green box");
    check(view.at<cv::Vec3b>(60 + 20, 120) == kRed, "judge: helmet VIOLATION -> red box");
    check(view.at<cv::Vec3b>(60 + 20, 220) == kGray, "judge: vest UNKNOWN -> gray box");
    check(view.at<cv::Vec3b>(200 + 10, 20) == kGray, "judge: TENTATIVE stays gray");

    // ID 글자 배경도 박스와 같은 색. 위반 항목이 붙은 라벨 크기로 그려짐
    const cv::Rect label2 = workerLabelRect(tracks[1].box, workerLabel(2, JudgeState::VIOLATION, JudgeState::OK), frame.size(), options);
    check(labelDrawn(view, label2, kRed), "judge: violation label (ID 2 | No helmet) uses the box color");
}

// 박스 위쪽 변(y행, x1~x2)에서 color 픽셀과 배경 픽셀 수
void edgePixels(const cv::Mat& image, int y, int x1, int x2, const cv::Vec3b& color, int& on, int& off)
{
    on = 0;
    off = 0;
    for (int x = x1; x <= x2; ++x) {
        const cv::Vec3b p = image.at<cv::Vec3b>(y, x);
        if (p == color) ++on;
        else if (p == kBackground) ++off;
    }
}

void testDashedBox()
{
    const cv::Mat frame = blankFrame();
    const RenderOptions options;
    const std::vector<TrackState> tracks = {
        track(1, TrackState::CONFIRMED, 20, 60, 80, 120),
        track(2, TrackState::CONFIRMED, 160, 60, 80, 120),
    };
    const std::vector<TrackJudge> judges = {
        { 1, JudgeState::SUSPECT, JudgeState::OK },       // 확인 중 -> 점선
        { 2, JudgeState::UNKNOWN, JudgeState::UNKNOWN },  // 판단 불가 -> 실선
    };
    const cv::Mat view = drawWorkers(frame, tracks, judges, options);

    // 박스 아래 변으로 확인 (위 변에는 ID 글자가 붙지 않지만 아래 변이 더 확실히 비어 있음)
    int on = 0, off = 0;
    edgePixels(view, 180, 25, 95, kGray, on, off);
    check(on > 0 && off > 0, "dashed: SUSPECT -> gray dashed edge (lines and gaps)");
    edgePixels(view, 180, 165, 235, kGray, on, off);
    check(on > 0 && off == 0, "dashed: UNKNOWN -> gray solid edge");
}

void testSummaryCounts()
{
    using S = JudgeState;
    const std::vector<TrackState> tracks = {
        track(1, TrackState::CONFIRMED, 0, 0, 10, 10),
        track(2, TrackState::CONFIRMED, 0, 0, 10, 10),
        track(3, TrackState::CONFIRMED, 0, 0, 10, 10),
        track(4, TrackState::CONFIRMED, 0, 0, 10, 10),
        track(5, TrackState::CONFIRMED, 0, 0, 10, 10),  // 판단 결과 없음 -> Checking
        track(6, TrackState::TENTATIVE, 0, 0, 10, 10),  // 세지 않음
        track(7, TrackState::LOST, 0, 0, 10, 10),       // 세지 않음
    };
    const std::vector<TrackJudge> judges = {
        { 1, S::OK, S::OK },
        { 2, S::OK, S::OK },
        { 3, S::VIOLATION, S::SUSPECT },
        { 4, S::SUSPECT, S::OK },
        { 6, S::OK, S::OK },
        { 7, S::VIOLATION, S::VIOLATION },
    };
    const WorkerCounts c = countWorkers(tracks, judges);
    check(c.workers == 5, "summary: counts CONFIRMED only (5)");
    check(c.ok == 2 && c.violation == 1 && c.checking == 2, "summary: OK 2, Violation 1, Checking 2 (same rule as box color)");
    check(summaryText(c) == "Workers 5 | OK 2 | Violation 1 | Checking 2", "summary: text format");
    check(summaryText(countWorkers({}, {})) == "Workers 0 | OK 0 | Violation 0 | Checking 0", "summary: no workers -> all 0");
}

void testSummaryBar()
{
    const cv::Mat frame(240, 640, CV_8UC3, cv::Scalar(kBackground));
    const cv::Mat original = frame.clone();
    const RenderOptions options;
    const std::vector<TrackState> tracks = { track(1, TrackState::CONFIRMED, 20, 100, 60, 100) };
    const std::vector<TrackJudge> judges = { { 1, JudgeState::OK, JudgeState::OK } };
    const cv::Mat view = drawSummaryBar(frame, tracks, judges, options);
    const int bar_h = summaryBarHeight(options);

    check(sameImage(frame, original), "bar: input frame is not changed");
    check(view.size() == frame.size() && view.type() == frame.type(), "bar: same size and type");
    check(bar_h > 0 && bar_h < 42, "bar: lower than the alert banner top (ALM-01 kBannerTop 42)");
    check(view.at<cv::Vec3b>(2, 2) != kBackground, "bar: top strip is darkened");
    check(changedPixels(view, cv::Rect(0, bar_h, view.cols, view.rows - bar_h)) == 0, "bar: nothing drawn below the bar");
    // 오른쪽 정렬: 왼쪽(FPS 글자 자리)에는 글자가 없음 -> 띠 색 하나뿐
    check(changedPixels(view, cv::Rect(0, 0, 150, bar_h)) == 150 * bar_h
        && cv::norm(view(cv::Rect(0, 0, 150, bar_h)), cv::Mat(bar_h, 150, CV_8UC3, cv::Scalar(view.at<cv::Vec3b>(2, 2))), cv::NORM_INF) == 0.0,
        "bar: text is right-aligned (left side, where FPS goes, stays empty)");

    // 글자 크기 설정을 따름, 빈 프레임
    RenderOptions big;
    big.font_scale = 1.2;
    check(summaryBarHeight(big) > bar_h, "bar: font_scale makes the bar taller");
    check(drawSummaryBar(cv::Mat(), tracks, judges, options).empty(), "bar: empty frame -> empty result");
    // 프레임이 바보다 낮아도 문제없이 그림
    const cv::Mat tiny(10, 50, CV_8UC3, cv::Scalar(kBackground));
    check(drawSummaryBar(tiny, tracks, judges, options).size() == tiny.size(), "bar: frame lower than the bar -> drawn without error");
}

void testEdgeCases()
{
    const cv::Mat frame = blankFrame();
    const RenderOptions options;

    // 박스가 없거나 프레임이 비어 있음
    check(sameImage(drawWorkers(frame, {}, {}, options), frame), "edge: no tracks -> same image");
    check(drawWorkers(cv::Mat(), { track(1, TrackState::CONFIRMED, 10, 10, 50, 50) }, {}, options).empty(),
        "edge: empty frame -> empty result");

    // 완전히 화면 밖이거나 NaN인 박스는 그리지 않음
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<TrackState> outside = {
        track(1, TrackState::CONFIRMED, -200, 50, 100, 100),
        track(2, TrackState::CONFIRMED, 400, 50, 100, 100),
        track(3, TrackState::CONFIRMED, 50, 300, 100, 100),
        track(4, TrackState::CONFIRMED, nan, 50, 100, 100),
    };
    check(sameImage(drawWorkers(frame, outside, {}, options), frame), "edge: boxes fully outside or NaN -> nothing drawn");

    // 화면 위 끝에 붙은 박스: 글자가 박스 안쪽에 그려짐
    const TrackState top = track(5, TrackState::CONFIRMED, 100, 0, 80, 150);
    const cv::Mat view = drawWorkers(frame, { top }, {}, options);
    const cv::Rect label = workerLabelRect(top.box, workerLabel(5, JudgeState::UNKNOWN, JudgeState::UNKNOWN), frame.size(), options);
    check(label.y == 0 && labelDrawn(view, label, kGray), "edge: box at the top edge -> label drawn inside");

    // 화면보다 큰 박스도 문제없이 그림
    const cv::Mat big = drawWorkers(frame, { track(6, TrackState::CONFIRMED, -50, -50, 500, 400) }, {}, options);
    check(!sameImage(big, frame), "edge: box bigger than the screen -> drawn without error");
}

}  // namespace 끝

int main()
{
    testLabelText();
    testLabelPosition();
    testColorRule();
    testOnlyConfirmed();
    testJudgeColors();
    testDashedBox();
    testSummaryCounts();
    testSummaryBar();
    testEdgeCases();

    std::cout << (g_failed == 0 ? "[INFO] All tests passed\n" : "[INFO] Some tests failed\n");
    return g_failed == 0 ? 0 : 1;
}
