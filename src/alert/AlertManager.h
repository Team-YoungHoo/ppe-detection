// ALM-01 경고 표시, ALM-04 중복 처리
//
// 1. 착용 판단(JDG-06)이 낸 경고 이벤트를 받음
// 2. (작업자 ID, 항목)마다 한 번만 받아들임. 같은 조합의 이벤트가 또 오면 무시함
// 3. 그 작업자의 항목 상태가 VIOLATION이 아니게 되거나 트랙이 사라지면 표시를 해제함
//    상태 머신은 VIOLATION에서 OK로만 빠져나가므로 "VIOLATION이 아님"은 "OK로 돌아감"과 같음
// 4. 받아들인 경고는 banner_sec 동안 화면 위쪽 배너로 보여 줌
//
// 화면 글자는 영어 (cv::putText는 한글을 그리지 못함)
// 알려진 한계: 같은 사람이 새 ID를 받으면 다시 경고함 (EVL-04 ID 전환 지표와 함께 평가)

#pragma once

#include "alert/AlertOptions.h"
#include "common/Types.h"

#include <opencv2/core.hpp>

#include <set>
#include <string>
#include <utility>
#include <vector>

class AlertManager {
public:
    explicit AlertManager(const AlertOptions& options = AlertOptions()) : options_(options) {}

    // tracks: 이번 프레임의 트랙별 상태 (JudgeOutput::tracks). 여기 없는 트랙은 삭제된 것으로 봄
    // events: 이번 프레임의 경고 이벤트 (JudgeOutput::alerts)
    // 반환: 중복이 아니라서 새로 받아들인 경고. 캡처·기록은 이 경고만 함
    std::vector<AlertEvent> update(const std::vector<AlertEvent>& events,
        const std::vector<TrackJudge>& tracks, double time_sec);

    // time_sec에 화면에 떠 있어야 하는 배너 문구. 오래된 것부터, 최대 max_banners개
    std::vector<std::string> activeBanners(double time_sec) const;

    // 지금까지 받아들인 모든 경고 (경고 목록 UI-03용)
    const std::vector<AlertEvent>& history() const { return history_; }

    // 경고 문구. 예: "[ALERT] ID 3: No helmet"
    static std::string message(const AlertEvent& event);

    // 처음 상태로 되돌림
    void reset();

private:
    struct Banner {
        std::string text;
        double start;
    };

    AlertOptions options_;
    std::set<std::pair<int, std::string>> alerted_;  // 이미 경고한 (track_id, item)
    std::vector<Banner> banners_;
    std::vector<AlertEvent> history_;
};

// 배너 문구를 프레임 위쪽에 빨간 띠로 그림 (FPS 표시 아래). 원본은 바꾸지 않고 새 이미지를 반환함
cv::Mat drawAlertBanners(const cv::Mat& frame, const std::vector<std::string>& banners);
