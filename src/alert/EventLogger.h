// ALM-03 경고 기록 저장
//
// 경고 하나를 CSV 한 줄로 기록하고 바로 저장(flush)함
// 열: event_id, video_file, frame_idx, time_sec, track_id, item, not_wearing_ratio, capture_path
// 파일이 없으면 헤더를 쓰고 만들고, 있으면 뒤에 이어 씀 (event_id는 실행할 때마다 1부터 시작)
// 파일을 열 수 없으면 오류를 출력하고(종료하지 않음) 기록을 메모리에 두었다가
// 다음 경고 때와 close()·소멸 때 다시 저장을 시도함

#pragma once

#include "alert/AlertOptions.h"
#include "common/Types.h"

#include <string>
#include <vector>

class EventLogger {
public:
    // video_file: 기록할 입력 이름 (영상 경로 또는 카메라 번호)
    EventLogger(const AlertOptions& options, const std::string& video_file);
    ~EventLogger();

    EventLogger(const EventLogger&) = delete;
    EventLogger& operator=(const EventLogger&) = delete;

    // 한 줄을 기록함. 파일에 썼으면 true, 메모리에만 남았으면 false
    bool log(const AlertEvent& event, const std::string& capture_path);

    // 남은 기록을 한 번 더 저장해 봄. 다 썼으면 true
    bool close();

    // 아직 파일에 쓰지 못한 줄 수
    size_t pending() const { return pending_.size(); }

    // CSV 한 줄 (줄바꿈 없음). 쉼표·따옴표가 든 값은 따옴표로 감쌈
    std::string row(const AlertEvent& event, const std::string& capture_path) const;
    static std::string header();

private:
    bool flushPending();

    AlertOptions options_;
    std::string video_file_;
    std::vector<std::string> pending_;
    bool reported_ = false;  // 열기 실패 오류를 한 번만 출력함
};
