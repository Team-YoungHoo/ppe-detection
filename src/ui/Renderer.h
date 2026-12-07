// 관리자 모니터링 화면 그리기 (UI-02, UI-04)
//
// UI-02 작업자 박스를 착용 판단(JDG-06) 결과에 따른 색으로 그림
//   안전모·조끼 중 하나라도 VIOLATION -> 빨강
//   안전모·조끼 모두 OK                 -> 초록
//   그 외 (SUSPECT, UNKNOWN이 섞임)     -> 회색
//     SUSPECT는 아직 경고 전(명세 기본값: 빨강은 VIOLATION부터)이지만
//     미착용 의심인 사람이 초록으로 보이지 않도록 회색으로 둠
//     SUSPECT가 하나라도 있으면 회색 점선 박스로 그려 "확인 중(경고 직전)"을 판단 불가(실선)와 구분함
//   판단 결과가 없는 CONFIRMED 트랙과 TENTATIVE 트랙은 회색
// UI-02 화면 위쪽 요약 바: "Workers 5 | OK 3 | Violation 1 | Checking 1"
//   CONFIRMED 작업자만 셈. 박스 색과 같은 기준 (빨강 = Violation, 초록 = OK, 나머지 = Checking)
//   글자는 오른쪽 정렬 (--debug-draw일 때 왼쪽 위 FPS 글자와 겹치지 않게)
//   높이는 경고 배너 시작 위치(ALM-01 kBannerTop = 42px)보다 낮게 둠
// UI-04 CONFIRMED 작업자의 박스 왼쪽 위에 "ID n"을 씀
//   VIOLATION 항목이 있으면 무엇이 문제인지 붙임: "ID 3 | No helmet", "ID 3 | No vest", "ID 3 | No helmet, vest"
//   ('·'는 cv::putText가 그리지 못해 '|'를 씀)
//   TENTATIVE(아직 확정 전)는 ID 없이 박스만 그리고, LOST(놓친 상태)는 그리지 않음
//   박스 위쪽에 글자 공간이 없으면(화면 위 끝에 붙은 박스) 박스 안쪽 위에 씀
// 좌표는 모두 원본 프레임 픽셀

#pragma once

#include "common/Types.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// 설정값 (configs/default.yaml의 ui: 섹션과 같은 기본값)
struct RenderOptions {
    double font_scale = 0.6;                               // ui.font_scale (ID 글자, 경고 목록 글자)
    cv::Scalar color_ok = cv::Scalar(0, 200, 0);           // ui.color_ok (BGR, 초록)
    cv::Scalar color_violation = cv::Scalar(0, 0, 255);    // ui.color_violation (BGR, 빨강)
    cv::Scalar color_unknown = cv::Scalar(160, 160, 160);  // ui.color_unknown (BGR, 회색)
    int panel_w = 320;                                     // ui.panel_w (UI-03 경고 목록 패널 폭, px)
    int max_rows = 10;                                     // ui.max_rows (UI-03 경고 목록 줄 수)
    cv::Scalar color_alert_helmet = cv::Scalar(255, 0, 255);  // ui.color_alert_helmet (BGR, 핑크. no-helmet 탐지 박스와 같음)
    cv::Scalar color_alert_vest = cv::Scalar(255, 170, 0);   // ui.color_alert_vest (BGR, 밝은 파랑. no-vest 탐지 박스와 같음)
    double alert_highlight_sec = 3.0;                      // ui.alert_highlight_sec (UI-03 새 경고 줄을 강조하는 시간, 영상 시간 초. 0이면 강조 안 함)
    cv::Scalar color_alert_new = cv::Scalar(0, 0, 120);    // ui.color_alert_new (BGR, 진한 빨강. 새 경고 줄 배경)
};

// 작업자 한 명의 화면 상태. 박스 색과 요약 바 집계가 같은 기준을 쓰도록 한곳에서 정함
enum class WorkerStatus { OK, VIOLATION, CHECKING };

// 안전모·조끼 판단 상태로 작업자 상태를 정함 (규칙은 파일 맨 위 UI-02)
WorkerStatus workerStatus(JudgeState helmet, JudgeState vest);

// 안전모·조끼 판단 상태로 박스 색을 고름 (규칙은 파일 맨 위 UI-02)
cv::Scalar workerColor(JudgeState helmet, JudgeState vest, const RenderOptions& options);

// 점선 박스로 그릴지: VIOLATION이 없고 SUSPECT가 하나라도 있음
bool workerSuspect(JudgeState helmet, JudgeState vest);

// 작업자 라벨 글자를 만듦. 예: "ID 3", "ID 3 | No helmet", "ID 3 | No helmet, vest"
// VIOLATION인 항목만 붙임 (SUSPECT·UNKNOWN·OK는 "ID n"만)
std::string workerLabel(int track_id, JudgeState helmet, JudgeState vest);

// 박스에 붙일 라벨 글자 배경의 위치를 계산함 (그리지는 않음)
// 박스 위쪽에 놓고, 공간이 없으면 박스 안쪽으로 내림. 가로는 화면 안으로 맞춤
// 라벨이 화면보다 넓으면 화면 폭으로 줄이고 x 0부터 둠 (넘치는 글자는 잘림)
cv::Rect workerLabelRect(const cv::Rect2f& box, const std::string& label, const cv::Size& frame,
    const RenderOptions& options);

// 작업자 박스와 ID를 그린 복사본을 반환함 (입력 프레임은 바꾸지 않음)
// judges: 트랙별 착용 판단 결과 (JudgeOutput::tracks). track_id로 짝을 찾음
// 박스가 화면 밖으로 나가면 화면 안으로 잘라서 그리고, 완전히 밖이면 그리지 않음
cv::Mat drawWorkers(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const std::vector<TrackJudge>& judges, const RenderOptions& options = RenderOptions());

// 요약 바 집계 결과
struct WorkerCounts {
    int workers = 0;    // CONFIRMED 작업자 수
    int ok = 0;         // 초록
    int violation = 0;  // 빨강
    int checking = 0;   // 회색 (SUSPECT, UNKNOWN, 판단 결과 없음)
};

// CONFIRMED 작업자를 상태별로 셈. TENTATIVE·LOST는 세지 않음, 판단 결과가 없으면 Checking
WorkerCounts countWorkers(const std::vector<TrackState>& tracks, const std::vector<TrackJudge>& judges);

// 요약 바 글자. 예: "Workers 5 | OK 3 | Violation 1 | Checking 1"
std::string summaryText(const WorkerCounts& counts);

// 요약 바 높이 (px). 글자 크기(ui.font_scale)에 따라 정해짐
int summaryBarHeight(const RenderOptions& options);

// 화면 위쪽에 반투명 요약 바를 그린 복사본을 반환함 (입력 프레임은 바꾸지 않음)
// 숫자는 박스 색과 같은 색 (OK 초록, Violation 빨강, Checking 회색)
cv::Mat drawSummaryBar(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const std::vector<TrackJudge>& judges, const RenderOptions& options = RenderOptions());
