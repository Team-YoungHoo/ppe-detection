#include "alert/AlertManager.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <map>

namespace {

// 화면 배너 모양
const int kBannerTop = 42;          // FPS 글자(왼쪽 위) 아래부터 그림
const int kLineHeight = 32;
const double kFontScale = 0.7;
const int kFontThickness = 2;
const double kBannerAlpha = 0.75;   // 빨간 띠의 불투명도

bool isViolation(const TrackJudge& t, const std::string& item)
{
    return (item == "helmet" ? t.helmet : t.vest) == JudgeState::VIOLATION;
}

}  // namespace 끝

std::vector<AlertEvent> AlertManager::update(const std::vector<AlertEvent>& events,
    const std::vector<TrackJudge>& tracks, double time_sec)
{
    // 1. 해제: VIOLATION이 아니게 된 항목과 사라진 트랙
    std::map<int, const TrackJudge*> alive;
    for (const TrackJudge& t : tracks) alive[t.track_id] = &t;
    for (auto it = alerted_.begin(); it != alerted_.end();) {
        const auto found = alive.find(it->first);
        const bool keep = found != alive.end() && isViolation(*found->second, it->second);
        it = keep ? std::next(it) : alerted_.erase(it);
    }

    // 2. 새 경고: 이미 경고한 조합은 무시함
    std::vector<AlertEvent> accepted;
    for (const AlertEvent& e : events) {
        if (!alerted_.insert({ e.track_id, e.item }).second) continue;
        accepted.push_back(e);
        history_.push_back(e);
        if (options_.banner_sec > 0.0) banners_.push_back({ message(e), time_sec });
    }

    // 3. 시간이 지난 배너를 지움
    banners_.erase(std::remove_if(banners_.begin(), banners_.end(),
                       [&](const Banner& b) { return time_sec - b.start >= options_.banner_sec; }),
        banners_.end());
    return accepted;
}

std::vector<std::string> AlertManager::activeBanners(double time_sec) const
{
    std::vector<std::string> out;
    for (const Banner& b : banners_) {
        // 시간이 거꾸로 가는 경우(파일을 처음부터 다시 재생 등)에도 시작 전 배너는 보이지 않게 함
        if (time_sec >= b.start && time_sec - b.start < options_.banner_sec) out.push_back(b.text);
    }
    const size_t limit = static_cast<size_t>(options_.max_banners);
    if (out.size() > limit) out.erase(out.begin(), out.end() - static_cast<std::ptrdiff_t>(limit));
    return out;
}

std::string AlertManager::message(const AlertEvent& event)
{
    const char* what = event.item == "helmet" ? "No helmet" : event.item == "vest" ? "No vest" : "No gear";
    return "[ALERT] ID " + std::to_string(event.track_id) + ": " + what;
}

void AlertManager::reset()
{
    alerted_.clear();
    banners_.clear();
    history_.clear();
}

cv::Mat drawAlertBanners(const cv::Mat& frame, const std::vector<std::string>& banners)
{
    if (frame.empty() || banners.empty()) return frame;
    cv::Mat view = frame.clone();
    if (view.channels() == 1) cv::cvtColor(view, view, cv::COLOR_GRAY2BGR);

    const int top = std::min(kBannerTop, view.rows);
    const int bottom = std::min(top + kLineHeight * static_cast<int>(banners.size()), view.rows);
    if (bottom <= top) return view;

    // 반투명 빨간 띠
    const cv::Rect band(0, top, view.cols, bottom - top);
    cv::Mat roi = view(band);
    const cv::Mat red(roi.size(), roi.type(), cv::Scalar(0, 0, 200));
    cv::addWeighted(red, kBannerAlpha, roi, 1.0 - kBannerAlpha, 0.0, roi);

    for (size_t i = 0; i < banners.size(); ++i) {
        const int baseline_y = top + kLineHeight * static_cast<int>(i) + kLineHeight - 9;
        if (baseline_y >= view.rows) break;
        cv::putText(view, banners[i], cv::Point(10, baseline_y), cv::FONT_HERSHEY_SIMPLEX, kFontScale,
            cv::Scalar(255, 255, 255), kFontThickness, cv::LINE_AA);
    }
    return view;
}
