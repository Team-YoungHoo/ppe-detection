#include "ui/Renderer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace {

const int kBoxThickness = 2;
const int kFontFace = cv::FONT_HERSHEY_SIMPLEX;
const int kFontThickness = 1;
const int kLabelPadding = 3;  // 글자 주변 여백

// 배경이 밝으면 검은 글자, 어두우면 흰 글자 (회색·초록·빨강 배경 모두 읽히게)
cv::Scalar textColorOn(const cv::Scalar& background)
{
    const double luminance = 0.114 * background[0] + 0.587 * background[1] + 0.299 * background[2];
    return luminance > 140.0 ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
}

}  // namespace 끝

cv::Scalar workerColor(JudgeState helmet, JudgeState vest, const RenderOptions& options)
{
    if (helmet == JudgeState::VIOLATION || vest == JudgeState::VIOLATION) return options.color_violation;
    if (helmet == JudgeState::OK && vest == JudgeState::OK) return options.color_ok;
    return options.color_unknown;
}

std::string workerLabel(int track_id)
{
    return "ID " + std::to_string(track_id);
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

        // 판단 결과가 없는 트랙(TENTATIVE 포함)은 회색
        cv::Scalar color = options.color_unknown;
        const auto judged = std::find_if(judges.begin(), judges.end(),
            [&t](const TrackJudge& j) { return j.track_id == t.id; });
        if (t.state == TrackState::CONFIRMED && judged != judges.end()) {
            color = workerColor(judged->helmet, judged->vest, options);
        }
        cv::rectangle(view, p1, p2, color, kBoxThickness);

        if (t.state != TrackState::CONFIRMED) continue;  // TENTATIVE는 ID를 쓰지 않음
        const std::string text = workerLabel(t.id);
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
