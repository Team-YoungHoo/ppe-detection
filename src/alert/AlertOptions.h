// ALM-01~04 경고·기록 설정값
//
// configs/default.yaml의 alert: 섹션이 생기면 같은 기본값으로 맞춤 (Config 로더 SYS-03 전까지 이 값을 씀)
// 경로는 UTF-8 문자열. 상대 경로는 프로그램을 실행한 폴더 기준

#pragma once

#include <cmath>
#include <string>

struct AlertOptions {
    // ALM-01 화면 경고 배너
    double banner_sec = 3.0;  // 배너 유지 시간 (영상 시간 기준). 0이면 배너를 띄우지 않음
    int max_banners = 3;      // 동시에 보여 줄 배너 수. 넘으면 최근 것만 보여 줌

    // ALM-02 캡처 이미지
    std::string capture_dir = "output/captures";
    int jpeg_quality = 90;    // 0~100

    // ALM-03 경고 기록
    std::string csv_path = "output/events.csv";

    // 값이 맞는지 검사함. 잘못된 값이면 false와 이유를 반환함
    bool validate(std::string& error) const
    {
        if (!(banner_sec >= 0.0) || !std::isfinite(banner_sec)) {
            error = "alert.banner_sec must be 0 or more";
        } else if (max_banners < 1) {
            error = "alert.max_banners must be 1 or more";
        } else if (jpeg_quality < 0 || jpeg_quality > 100) {
            error = "alert.jpeg_quality must be 0~100";
        } else if (capture_dir.empty() || csv_path.empty()) {
            error = "alert.capture_dir and alert.csv_path must not be empty";
        } else {
            return true;
        }
        return false;
    }
};
