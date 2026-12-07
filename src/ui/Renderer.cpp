#include "ui/Renderer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace {

const int kBoxThickness = 2;
const int kFontFace = cv::FONT_HERSHEY_SIMPLEX;
const int kFontThickness = 1;
const int kLabelPadding = 3;  // 글자 주변 여백
const int kDashLength = 10;   // 점선 박스의 선 길이 (px)
const int kDashGap = 6;       // 점선 박스의 빈칸 길이 (px)
const int kBarPadding = 8;    // 요약 바 글자 위아래 여백 (px)
const int kBarMargin = 10;    // 요약 바 글자 오른쪽 여백 (px)
const double kBarAlpha = 0.6; // 요약 바 배경의 불투명도
const cv::Scalar kBarColor(20, 20, 20);          // 요약 바 배경 (거의 검정)
const cv::Scalar kBarTextColor(255, 255, 255);   // "Workers n" 글자 (흰색)
const cv::Scalar kBarSeparatorColor(130, 130, 130);  // " | " 구분 글자 (회색)
const char* kBarSeparator = " | ";

// 배경이 밝으면 검은 글자, 어두우면 흰 글자 (회색·초록·빨강 배경 모두 읽히게)
cv::Scalar textColorOn(const cv::Scalar& background)
{
    const double luminance = 0.114 * background[0] + 0.587 * background[1] + 0.299 * background[2];
    return luminance > 140.0 ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
}

// 직선 p1-p2를 kDashLength 선, kDashGap 빈칸으로 나눠 그림
void drawDashedLine(cv::Mat& image, const cv::Point& p1, const cv::Point& p2, const cv::Scalar& color)
{
    const double length = std::hypot(p2.x - p1.x, p2.y - p1.y);
    if (length < 1.0) {
        cv::line(image, p1, p2, color, kBoxThickness);
        return;
    }
    const double dx = (p2.x - p1.x) / length;
    const double dy = (p2.y - p1.y) / length;
    for (double s = 0.0; s < length; s += kDashLength + kDashGap) {
        const double e = std::min(s + kDashLength, length);
        const cv::Point a(static_cast<int>(std::lround(p1.x + dx * s)), static_cast<int>(std::lround(p1.y + dy * s)));
        const cv::Point b(static_cast<int>(std::lround(p1.x + dx * e)), static_cast<int>(std::lround(p1.y + dy * e)));
        cv::line(image, a, b, color, kBoxThickness);
    }
}

void drawDashedRect(cv::Mat& image, const cv::Point& p1, const cv::Point& p2, const cv::Scalar& color)
{
    drawDashedLine(image, p1, cv::Point(p2.x, p1.y), color);  // 위
    drawDashedLine(image, cv::Point(p2.x, p1.y), p2, color);  // 오른쪽
    drawDashedLine(image, p2, cv::Point(p1.x, p2.y), color);  // 아래
    drawDashedLine(image, cv::Point(p1.x, p2.y), p1, color);  // 왼쪽
}

const TrackJudge* findJudge(const std::vector<TrackJudge>& judges, int track_id)
{
    const auto it = std::find_if(judges.begin(), judges.end(),
        [track_id](const TrackJudge& j) { return j.track_id == track_id; });
    return it == judges.end() ? nullptr : &*it;
}

}  // namespace 끝

WorkerStatus workerStatus(JudgeState helmet, JudgeState vest)
{
    if (helmet == JudgeState::VIOLATION || vest == JudgeState::VIOLATION) return WorkerStatus::VIOLATION;
    if (helmet == JudgeState::OK && vest == JudgeState::OK) return WorkerStatus::OK;
    return WorkerStatus::CHECKING;
}

cv::Scalar workerColor(JudgeState helmet, JudgeState vest, const RenderOptions& options)
{
    switch (workerStatus(helmet, vest)) {
    case WorkerStatus::VIOLATION: return options.color_violation;
    case WorkerStatus::OK: return options.color_ok;
    default: return options.color_unknown;
    }
}

bool workerSuspect(JudgeState helmet, JudgeState vest)
{
    return workerStatus(helmet, vest) == WorkerStatus::CHECKING
        && (helmet == JudgeState::SUSPECT || vest == JudgeState::SUSPECT);
}

std::string workerLabel(int track_id, JudgeState helmet, JudgeState vest)
{
    std::string label = "ID " + std::to_string(track_id);
    const bool no_helmet = helmet == JudgeState::VIOLATION;
    const bool no_vest = vest == JudgeState::VIOLATION;
    if (no_helmet && no_vest) label += " | No helmet, vest";
    else if (no_helmet) label += " | No helmet";
    else if (no_vest) label += " | No vest";
    return label;
}

cv::Rect workerLabelRect(const cv::Rect2f& box, const std::string& label, const cv::Size& frame,
    const RenderOptions& options)
{
    int baseline = 0;
    const cv::Size text = cv::getTextSize(label, kFontFace, options.font_scale, kFontThickness, &baseline);
    const int w = std::min(text.width + kLabelPadding * 2, frame.width);
    const int h = std::min(text.height + baseline + kLabelPadding * 2, frame.height);

    // 박스 왼쪽 위 모서리 (화면 밖이면 화면 안으로 맞춤)
    const int left = std::clamp(static_cast<int>(std::lround(box.x)), 0, frame.width - w);
    const int top = std::clamp(static_cast<int>(std::lround(box.y)), 0, frame.height - 1);

    // 박스 위에 공간이 없으면 박스 안쪽 위에 씀
    int y = top - h;
    if (y < 0) y = std::min(top, frame.height - h);
    return cv::Rect(left, y, w, h);
}

cv::Mat drawWorkers(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const std::vector<TrackJudge>& judges, const RenderOptions& options)
{
    cv::Mat view = frame.clone();
    if (view.empty()) return view;

    const int max_x = view.cols - 1;
    const int max_y = view.rows - 1;

    // 박스가 다른 사람의 ID 글자를 덮지 않도록 박스를 모두 그린 뒤 글자를 그림
    struct Label { std::string text; cv::Rect rect; cv::Scalar color; };
    std::vector<Label> labels;

    for (const TrackState& t : tracks) {
        if (t.state == TrackState::LOST) continue;

        const float right = t.box.x + t.box.width;
        const float bottom = t.box.y + t.box.height;
        if (!std::isfinite(right) || !std::isfinite(bottom)) continue;

        // 완전히 화면 밖인 박스는 그리지 않음
        if (right < 0.0f || bottom < 0.0f || t.box.x > max_x || t.box.y > max_y) continue;

        // 화면 안으로 잘라서 그림
        const cv::Point p1(std::clamp(static_cast<int>(std::lround(t.box.x)), 0, max_x),
            std::clamp(static_cast<int>(std::lround(t.box.y)), 0, max_y));
        const cv::Point p2(std::clamp(static_cast<int>(std::lround(right)), 0, max_x),
            std::clamp(static_cast<int>(std::lround(bottom)), 0, max_y));

        // 판단 결과가 없는 트랙(TENTATIVE 포함)은 회색 실선
        cv::Scalar color = options.color_unknown;
        bool dashed = false;
        const TrackJudge* judged = t.state == TrackState::CONFIRMED ? findJudge(judges, t.id) : nullptr;
        if (judged != nullptr) {
            color = workerColor(judged->helmet, judged->vest, options);
            dashed = workerSuspect(judged->helmet, judged->vest);
        }
        if (dashed) {
            drawDashedRect(view, p1, p2, color);
        } else {
            cv::rectangle(view, p1, p2, color, kBoxThickness);
        }

        if (t.state != TrackState::CONFIRMED) continue;  // TENTATIVE는 ID를 쓰지 않음
        // 판단 결과가 없으면 위반 항목 없이 "ID n"만
        const std::string text = judged == nullptr ? workerLabel(t.id, JudgeState::UNKNOWN, JudgeState::UNKNOWN)
                                                   : workerLabel(t.id, judged->helmet, judged->vest);
        labels.push_back({ text, workerLabelRect(t.box, text, view.size(), options), color });
    }

    for (const Label& label : labels) {
        int baseline = 0;
        const cv::Size text = cv::getTextSize(label.text, kFontFace, options.font_scale, kFontThickness, &baseline);
        cv::rectangle(view, label.rect, label.color, cv::FILLED);
        cv::putText(view, label.text, cv::Point(label.rect.x + kLabelPadding, label.rect.y + kLabelPadding + text.height),
            kFontFace, options.font_scale, textColorOn(label.color), kFontThickness, cv::LINE_AA);
    }
    return view;
}

WorkerCounts countWorkers(const std::vector<TrackState>& tracks, const std::vector<TrackJudge>& judges)
{
    WorkerCounts counts;
    for (const TrackState& t : tracks) {
        if (t.state != TrackState::CONFIRMED) continue;
        ++counts.workers;
        const TrackJudge* judged = findJudge(judges, t.id);
        const WorkerStatus status = judged == nullptr ? WorkerStatus::CHECKING : workerStatus(judged->helmet, judged->vest);
        if (status == WorkerStatus::OK) ++counts.ok;
        else if (status == WorkerStatus::VIOLATION) ++counts.violation;
        else ++counts.checking;
    }
    return counts;
}

std::string summaryText(const WorkerCounts& counts)
{
    return "Workers " + std::to_string(counts.workers) + kBarSeparator + "OK " + std::to_string(counts.ok)
        + kBarSeparator + "Violation " + std::to_string(counts.violation) + kBarSeparator + "Checking "
        + std::to_string(counts.checking);
}

int summaryBarHeight(const RenderOptions& options)
{
    int baseline = 0;
    const cv::Size text = cv::getTextSize("Workers 0", kFontFace, options.font_scale, kFontThickness, &baseline);
    return text.height + baseline + kBarPadding * 2;
}

cv::Mat drawSummaryBar(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const std::vector<TrackJudge>& judges, const RenderOptions& options)
{
    cv::Mat view = frame.clone();
    if (view.empty()) return view;

    // 반투명 띠
    const int bar_h = std::min(summaryBarHeight(options), view.rows);
    cv::Mat roi = view(cv::Rect(0, 0, view.cols, bar_h));
    const cv::Mat dark(roi.size(), roi.type(), kBarColor);
    cv::addWeighted(dark, kBarAlpha, roi, 1.0 - kBarAlpha, 0.0, roi);

    // 글자 조각마다 색을 달리함 (숫자는 박스 색과 같게)
    const WorkerCounts counts = countWorkers(tracks, judges);
    struct Part { std::string text; cv::Scalar color; };
    const std::vector<Part> parts = {
        { "Workers " + std::to_string(counts.workers), kBarTextColor },
        { kBarSeparator, kBarSeparatorColor },
        { "OK " + std::to_string(counts.ok), options.color_ok },
        { kBarSeparator, kBarSeparatorColor },
        { "Violation " + std::to_string(counts.violation), options.color_violation },
        { kBarSeparator, kBarSeparatorColor },
        { "Checking " + std::to_string(counts.checking), options.color_unknown },
    };

    int baseline = 0;
    const cv::Size total = cv::getTextSize(summaryText(counts), kFontFace, options.font_scale, kFontThickness, &baseline);
    int x = std::max(kBarMargin, view.cols - kBarMargin - total.width);  // 오른쪽 정렬, 화면이 좁으면 왼쪽부터
    const int y = kBarPadding + total.height;
    for (const Part& part : parts) {
        cv::putText(view, part.text, cv::Point(x, y), kFontFace, options.font_scale, part.color, kFontThickness, cv::LINE_AA);
        x += cv::getTextSize(part.text, kFontFace, options.font_scale, kFontThickness, &baseline).width;
    }
    return view;
}
