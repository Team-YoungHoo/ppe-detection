// 관리자 모니터링 화면 그리기 (UI-02, UI-04)
//
// UI-02 작업자 박스를 착용 판단(JDG-06) 결과에 따른 색으로 그림
//   안전모·조끼 중 하나라도 VIOLATION -> 빨강
//   안전모·조끼 모두 OK                 -> 초록
//   그 외 (SUSPECT, UNKNOWN이 섞임)     -> 회색
//     SUSPECT는 아직 경고 전(명세 기본값: 빨강은 VIOLATION부터)이지만
//     미착용 의심인 사람이 초록으로 보이지 않도록 회색으로 둠
//   판단 결과가 없는 CONFIRMED 트랙과 TENTATIVE 트랙은 회색
// UI-04 CONFIRMED 작업자의 박스 왼쪽 위에 "ID n"을 씀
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
};

// 안전모·조끼 판단 상태로 박스 색을 고름 (규칙은 파일 맨 위 UI-02)
cv::Scalar workerColor(JudgeState helmet, JudgeState vest, const RenderOptions& options);

// "ID n" 글자를 만듦. 예: "ID 3"
std::string workerLabel(int track_id);

// 박스에 붙일 "ID n" 글자 배경의 위치를 계산함 (그리지는 않음)
// 박스 위쪽에 놓고, 공간이 없으면 박스 안쪽으로 내림. 가로는 화면 안으로 맞춤
cv::Rect workerLabelRect(const cv::Rect2f& box, const std::string& label, const cv::Size& frame,
    const RenderOptions& options);

// 작업자 박스와 ID를 그린 복사본을 반환함 (입력 프레임은 바꾸지 않음)
// judges: 트랙별 착용 판단 결과 (JudgeOutput::tracks). track_id로 짝을 찾음
// 박스가 화면 밖으로 나가면 화면 안으로 잘라서 그리고, 완전히 밖이면 그리지 않음
cv::Mat drawWorkers(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const std::vector<TrackJudge>& judges, const RenderOptions& options = RenderOptions());
