#include "pipeline/Pipeline.h"

#include "alert/AlertManager.h"
#include "alert/CaptureWriter.h"
#include "alert/EventLogger.h"
#include "common/Types.h"
#include "detect/IDetector.h"
#include "io/VideoSource.h"
#include "judge/ViolationJudge.h"
#include "preprocess/Letterbox.h"
#include "ui/DebugDraw.h"
#include "ui/AlertPanel.h"
#include "ui/MonitorWindow.h"
#include "ui/Renderer.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

const int kExitOk = 0;
const int kExitUnknownError = 1;
const int kExitVideoError = 2;
const int kExitConfigError = 4;

const int kPersonClassId = 0;  // classes.txt 첫 줄 (순서 변경 금지)

double elapsedMs(Clock::time_point from, Clock::time_point to)
{
    return std::chrono::duration<double, std::milli>(to - from).count();
}

// 일시정지처럼 한 번 튄 값에 흔들리지 않도록 중앙값을 씀
double medianMs(std::vector<double>& values)
{
    if (values.empty()) return 0.0;
    const auto mid = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

// 트랙 한 줄: 이번 프레임 판단(LOST면 빈칸)과 누적 상태
void writeJudgeLog(std::ofstream& log, const FrameData& data, const JudgeOutput& judged)
{
    static const char* kWear[] = { "WEARING", "NOT_WEARING", "UNKNOWN" };
    static const char* kState[] = { "OK", "SUSPECT", "VIOLATION", "UNKNOWN" };
    for (const TrackJudge& t : judged.tracks) {
        const auto r = std::find_if(judged.frame.begin(), judged.frame.end(),
            [&t](const WearResult& w) { return w.track_id == t.track_id; });
        const bool found = r != judged.frame.end();
        log << data.frame_idx << ',' << data.timestamp_sec << ',' << t.track_id << ','
            << (found ? kWear[static_cast<int>(r->helmet)] : "") << ','
            << (found ? kWear[static_cast<int>(r->vest)] : "") << ','
            << kState[static_cast<int>(t.helmet)] << ',' << kState[static_cast<int>(t.vest)] << '\n';
    }
}

}  // namespace 끝

Pipeline::Pipeline(const PipelineOptions& options) : options_(options)
{
}

int Pipeline::run()
{
    processed_ = 0;
    failed_ = 0;
    created_tracks_ = 0;
    confirmed_tracks_ = 0;
    alerts_.clear();

    std::string option_error;
    if (!options_.judge.validate(option_error) || !options_.alert.validate(option_error)) {
        std::cerr << "[ERROR] " << option_error << "\n";
        return kExitConfigError;
    }

    VideoSource source;
    if (!source.open(options_.input)) return kExitVideoError;

    // FPS 숫자는 개발·점검용이라 관리자 화면에는 --debug-draw일 때만 표시함 (평균 FPS 로그는 항상 출력)
    MonitorWindow window("Safety Monitor", options_.debug_draw);
    window.open(options_.display);

    Tracker tracker(options_.track);
    std::ofstream track_log;
    if (!options_.track_log.empty()) {
        track_log.open(options_.track_log);
        if (track_log) track_log << "frame,id,state,x,y,w,h\n";
        else std::cerr << "[WARN] Cannot open track log: " << options_.track_log << "\n";
    }

    ViolationJudge judge(options_.judge);
    std::ofstream judge_log;
    if (!options_.judge_log.empty()) {
        judge_log.open(options_.judge_log);
        if (judge_log) judge_log << "frame,time_sec,id,helmet,vest,helmet_state,vest_state\n";
        else std::cerr << "[WARN] Cannot open judge log: " << options_.judge_log << "\n";
    }

    // 경고·기록 (ALM-01~04). EventLogger는 run()이 어떻게 끝나든 소멸할 때 남은 기록을 저장함
    AlertManager alert_manager(options_.alert);
    const CaptureWriter capture(options_.alert, CaptureWriter::sourceName(options_.input));
    EventLogger event_log(options_.alert, options_.input);

    std::vector<double> read_ms, preprocess_ms, detect_ms, track_ms, judge_ms, alert_ms, display_ms;
    double capture_max_ms = 0.0;  // 경고가 난 프레임의 캡처·기록 시간 중 최댓값 (중앙값에는 잘 드러나지 않음)
    FrameData data{};
    int consecutive_fail = 0;
    int exit_code = kExitOk;
    const auto t_begin = Clock::now();

    while (true) {
        // 1. 영상 읽기 (VIN-01)
        const auto t_start = Clock::now();
        if (!source.next(data)) break;
        // 카메라 시간은 일시정지 중에도 흐르므로, 멈춘 시간이 미착용 지속 시간에 더해지지 않게 뺌
        if (source.isCamera()) data.timestamp_sec -= window.pausedSeconds();
        const auto t_read = Clock::now();

        // 2. 전처리 (VIN-02, VIN-03)
        const LetterboxResult input = letterbox(data.frame, options_.model_size, options_.pad_value);
        if (input.image.empty()) continue;
        const cv::Mat blob = toBlob(input.image, options_.scale, options_.swap_rb);
        const auto t_preprocess = Clock::now();

        // 3. 탐지 + 신뢰도 필터 + NMS + 좌표 역변환 (DET-02~04)
        // 실패하면 그 프레임을 건너뛰고, 연속으로 실패하면 종료 코드 1로 끝냄
        std::vector<Detection> detections;
        if (options_.detector != nullptr) {
            try {
                detections = options_.detector->detect(blob, input.info);
                consecutive_fail = 0;
            } catch (const std::exception& e) {
                ++failed_;
                ++consecutive_fail;
                std::cerr << "[WARN] Detection failed at frame " << data.frame_idx << ": " << e.what() << "\n";
                if (consecutive_fail >= options_.max_consecutive_fail) {
                    std::cerr << "[ERROR] Detection failed " << consecutive_fail << " frames in a row\n";
                    exit_code = kExitUnknownError;
                    break;
                }
                judge.skipFrame(data.timestamp_sec);
                continue;
            }
        }
        const auto t_detect = Clock::now();

        // 4. 탐지 결과 분류: 추적에는 person(class_id 0) 박스만 넘김
        //    장비 박스는 착용 판단(JDG-03, 04)이 클래스별로 골라 씀
        std::vector<Detection> persons;
        for (const Detection& d : detections) {
            if (d.class_id == kPersonClassId) persons.push_back(d);
        }

        // 5. 추적 (TRK-01~04)
        tracker.setFrameSize(data.frame.size());
        const std::vector<TrackState> tracks = tracker.update(persons, data.frame_idx);
        if (track_log) {
            static const char* kStateNames[] = { "TENTATIVE", "CONFIRMED", "LOST" };
            for (const TrackState& t : tracks) {
                track_log << data.frame_idx << ',' << t.id << ',' << kStateNames[t.state] << ','
                    << t.box.x << ',' << t.box.y << ',' << t.box.width << ',' << t.box.height << '\n';
            }
        }
        const auto t_track = Clock::now();

        // 6. 착용 판단 (JDG-03~06). 탐지기가 없으면 판단할 근거가 없으므로 건너뜀
        JudgeOutput judged;
        if (options_.detector != nullptr) {
            judged = judge.update(tracks, detections, data.frame.size(),
                data.frame_idx, data.timestamp_sec);
            if (judge_log) writeJudgeLog(judge_log, data, judged);
        }
        const auto t_judge = Clock::now();

        // 7. 경고 중복 처리 (ALM-04). 같은 (작업자 ID, 항목)은 VIOLATION이 풀리기 전까지 한 번만 받아들임
        const std::vector<AlertEvent> accepted =
            alert_manager.update(judged.alerts, judged.tracks, data.timestamp_sec);
        for (const AlertEvent& alert : accepted) {
            std::cout << AlertManager::message(alert) << " at " << alert.time_sec << " s (frame "
                << alert.frame_idx << ", ratio " << alert.ratio << ")\n";
        }
        const auto t_alert = Clock::now();

        // 8. 화면 그리기. 디버그 표시는 --debug-draw일 때만 그림 (DET-06)
        //    작업자 박스(착용 상태 색, UI-02)와 ID(UI-04)는 항상 그림. 디버그 표시 위에 그려 ID가 가려지지 않게 함
        //    창이 없어도 새 경고가 있으면 캡처에 쓸 화면을 그림 (ALM-02는 박스·ID가 그려진 화면을 저장)
        cv::Mat shown = data.frame;
        const bool draw = options_.detector != nullptr && (options_.display || !accepted.empty());
        if (draw) {
            if (options_.debug_draw) shown = drawDetections(data.frame, detections, options_.detector->classNames());
            shown = drawWorkers(shown, tracks, judged.tracks, options_.render);
            // 화면 위쪽 요약 바 (UI-02). 경고 목록 패널을 붙이기 전에 그려 카메라 화면 위에만 놓음
            shown = drawSummaryBar(shown, tracks, judged.tracks, options_.render);
        }

        // 9. 캡처 저장 (ALM-02) -> 경고 기록 (ALM-03). 배너·경고 목록이 작업자를 가리지 않도록 그 전에 저장함
        const auto t_capture_begin = Clock::now();
        for (const AlertEvent& alert : accepted) {
            event_log.log(alert, capture.save(shown, alert));
        }
        const auto t_capture_end = Clock::now();

        // 10. 경고 배너 (ALM-01), 경고 목록 (UI-03) 후 화면 출력 (UI-01)
        if (options_.display && options_.detector != nullptr) {
            shown = drawAlertBanners(shown, alert_manager.activeBanners(data.timestamp_sec));
            shown = drawAlertPanel(shown, alert_manager.history(), options_.render, data.timestamp_sec);
        }
        const bool keep_running = window.show(shown);
        const auto t_display = Clock::now();

        // 11. 단계별 소요 시간 기록
        read_ms.push_back(elapsedMs(t_start, t_read));
        preprocess_ms.push_back(elapsedMs(t_read, t_preprocess));
        detect_ms.push_back(elapsedMs(t_preprocess, t_detect));
        track_ms.push_back(elapsedMs(t_detect, t_track));
        judge_ms.push_back(elapsedMs(t_track, t_judge));
        // 경고 단계 = 중복 처리 + 캡처·기록. 화면 그리기는 경고 단계 사이에 있지만 화면 단계로 셈
        const double capture_ms = elapsedMs(t_capture_begin, t_capture_end);
        alert_ms.push_back(elapsedMs(t_judge, t_alert) + capture_ms);
        if (!accepted.empty()) capture_max_ms = std::max(capture_max_ms, capture_ms);
        display_ms.push_back(elapsedMs(t_alert, t_display) - capture_ms);
        ++processed_;

        if (!keep_running) break;
    }

    created_tracks_ = tracker.createdTracks();
    confirmed_tracks_ = tracker.confirmedTracks();
    alerts_ = alert_manager.history();
    event_log.close();  // 저장하지 못한 기록이 남아 있으면 여기서 다시 시도하고 오류를 출력함

    // 일시정지한 시간은 처리 시간이 아니므로 평균 FPS에서 뺌
    const double total_sec = elapsedMs(t_begin, Clock::now()) / 1000.0 - window.pausedSeconds();

    const auto helmet_alerts = std::count_if(alerts_.begin(), alerts_.end(),
        [](const AlertEvent& a) { return a.item == "helmet"; });
    const auto vest_alerts = std::count_if(alerts_.begin(), alerts_.end(),
        [](const AlertEvent& a) { return a.item == "vest"; });

    // Log.h(SYS-04)가 준비되면 교체
    std::cout << "[INFO] Processed frames: " << processed_ << "\n"
        << "[INFO] Failed frames: " << failed_ << "\n"
        << "[INFO] Tracks: created " << created_tracks_ << ", confirmed " << confirmed_tracks_ << "\n"
        << "[INFO] Alerts: " << alerts_.size() << " (helmet " << helmet_alerts << ", vest " << vest_alerts << ")\n";
    if (!alerts_.empty()) {
        std::cout << "[INFO] Alert records: " << options_.alert.csv_path << ", captures: "
            << options_.alert.capture_dir << "\n";
    }
    std::cout << "[INFO] Average FPS: " << (total_sec > 0.0 ? processed_ / total_sec : 0.0) << "\n"
        << "[INFO] Stage time (median ms): read " << medianMs(read_ms)
        << ", preprocess " << medianMs(preprocess_ms)
        << ", detect " << medianMs(detect_ms)
        << ", track " << medianMs(track_ms)
        << ", judge " << medianMs(judge_ms)
        << ", alert " << medianMs(alert_ms)
        << ", display " << medianMs(display_ms) << "\n";
    if (!alerts_.empty()) std::cout << "[INFO] Capture time (max ms): " << capture_max_ms << "\n";
    return exit_code;
}
