#include "ui/AlertPanel.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

const int kFontFace = cv::FONT_HERSHEY_SIMPLEX;
const int kFontThickness = 1;
const int kMargin = 10;      // 패널 가장자리 여백 (px)
const int kRowSpacing = 10;  // 줄 사이 간격 (px)
const cv::Scalar kPanelColor(40, 40, 40);    // 패널 배경 (진한 회색)
const cv::Scalar kTextColor(255, 255, 255);  // 알 수 없는 항목의 경고 글자 (흰색)
const cv::Scalar kEmptyColor(170, 170, 170); // "No alerts" 글자 (연한 회색)
const char* kEmpty = "No alerts";

int textWidth(const std::string& text, double font_scale)
{
    int baseline = 0;
    return cv::getTextSize(text, kFontFace, font_scale, kFontThickness, &baseline).width;
}

}  // namespace 끝

std::string alertLine(const AlertEvent& event)
{
    // 음수·NaN 시간은 0으로 봄
    const double sec = std::isfinite(event.time_sec) ? std::max(0.0, event.time_sec) : 0.0;
    const long long total = static_cast<long long>(std::floor(sec));
    char time[32];
    std::snprintf(time, sizeof(time), "[%02lld:%02lld]", total / 60, total % 60);

    // 문구는 경고 배너(AlertManager::message)와 같게 맞춤
    const char* what = event.item == "helmet" ? "No helmet" : event.item == "vest" ? "No vest" : "No gear";
    return std::string(time) + " ID " + std::to_string(event.track_id) + " " + what;
}

std::vector<std::string> alertPanelLines(const std::vector<AlertEvent>& history, int max_rows)
{
    if (history.empty()) return { kEmpty };

    std::vector<std::string> lines;
    const int rows = std::min(std::max(max_rows, 0), static_cast<int>(history.size()));
    for (int i = 0; i < rows; ++i) {
        lines.push_back(alertLine(history[history.size() - 1 - i]));  // 뒤(최신)부터
    }
    return lines;
}

cv::Scalar alertColor(const AlertEvent& event, const RenderOptions& options)
{
    if (event.item == "helmet") return options.color_alert_helmet;
    if (event.item == "vest") return options.color_alert_vest;
    return kTextColor;
}

bool alertIsNew(const AlertEvent& event, double now_sec, const RenderOptions& options)
{
    if (!(now_sec >= 0.0) || !(options.alert_highlight_sec > 0.0)) return false;
    const double age = now_sec - event.time_sec;
    return age >= 0.0 && age < options.alert_highlight_sec;
}

std::string fitText(const std::string& text, int max_width, double font_scale)
{
    if (textWidth(text, font_scale) <= max_width) return text;

    const std::string dots = "...";
    for (size_t keep = text.size(); keep-- > 0;) {
        const std::string candidate = text.substr(0, keep) + dots;
        if (textWidth(candidate, font_scale) <= max_width) return candidate;
    }
    return "";
}

cv::Mat drawAlertPanel(const cv::Mat& frame, const std::vector<AlertEvent>& history, const RenderOptions& options,
    double now_sec)
{
    if (frame.empty() || options.panel_w <= 0) return frame.clone();

    cv::Mat panel(frame.rows, options.panel_w, frame.type(), kPanelColor);

    int baseline = 0;
    const int text_h = cv::getTextSize("[00:00] ID 0", kFontFace, options.font_scale, kFontThickness, &baseline).height;
    const int row_h = text_h + baseline + kRowSpacing;
    const int max_width = options.panel_w - kMargin * 2;
    const std::vector<std::string> lines = alertPanelLines(history, options.max_rows);

    int y = kMargin + text_h;  // 첫 줄 글자 기준선
    for (size_t i = 0; i < lines.size(); ++i) {
        if (y + baseline > panel.rows - kMargin) break;  // 프레임이 낮으면 들어가는 줄까지만
        // lines[i]는 뒤에서 i번째(최신순) 경고
        const AlertEvent* event = history.empty() ? nullptr : &history[history.size() - 1 - i];
        const cv::Scalar color = event == nullptr ? kEmptyColor : alertColor(*event, options);
        // 새 경고 줄: 줄 높이 전체(위아래 줄 간격의 절반씩 포함)에 배경을 칠함
        if (event != nullptr && alertIsNew(*event, now_sec, options)) {
            const cv::Rect row(kMargin / 2, y - text_h - kRowSpacing / 2, panel.cols - kMargin, row_h);
            cv::rectangle(panel, row & cv::Rect(0, 0, panel.cols, panel.rows), options.color_alert_new, cv::FILLED);
        }
        cv::putText(panel, fitText(lines[i], max_width, options.font_scale), cv::Point(kMargin, y),
            kFontFace, options.font_scale, color, kFontThickness, cv::LINE_AA);
        y += row_h;
    }

    cv::Mat view;
    cv::hconcat(frame, panel, view);
    return view;
}
