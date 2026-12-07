// UI-03 경고 목록 패널
//
// 화면 오른쪽에 폭 panel_w의 패널을 붙이고(cv::hconcat) 최근 경고를 최신순으로 max_rows개까지 보여 줌
//   한 줄 형식: "[mm:ss] ID n No helmet" / "No vest"
//   글자 색: No helmet 핑크, No vest 밝은 파랑 (디버그 표시의 no-helmet·no-vest 박스 색과 같음)
//   경고가 없으면 "No alerts"
//   패널 폭을 넘는 글자는 "..."로 줄임
//   생긴 지 alert_highlight_sec초가 안 된 경고 줄은 배경을 color_alert_new로 칠해 강조함
// 화면 글자는 영어 (cv::putText는 한글을 그리지 못함. 경고 배너 ALM-01과 맞춤)
// 시간은 경고가 난 영상 시간(AlertEvent::time_sec). 카메라는 실행을 시작한 뒤 지난 시간

#pragma once

#include "common/Types.h"
#include "ui/Renderer.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// 경고 한 줄 글자. 예: "[01:23] ID 3 No helmet"
std::string alertLine(const AlertEvent& event);

// 패널에 쓸 줄 목록 (최신 경고가 맨 위, 최대 max_rows줄). 경고가 없으면 "No alerts" 한 줄
std::vector<std::string> alertPanelLines(const std::vector<AlertEvent>& history, int max_rows);

// 경고 항목에 맞는 글자 색. helmet·vest가 아니면 흰색
cv::Scalar alertColor(const AlertEvent& event, const RenderOptions& options);

// 새 경고인지: 0 <= now_sec - time_sec < alert_highlight_sec
// now_sec가 음수이거나 alert_highlight_sec가 0 이하이면 항상 false
bool alertIsNew(const AlertEvent& event, double now_sec, const RenderOptions& options);

// 글자 폭이 max_width(px)를 넘으면 뒤를 잘라 "..."를 붙임. "..."도 안 들어가면 빈 글자
std::string fitText(const std::string& text, int max_width, double font_scale);

// 프레임 오른쪽에 경고 목록 패널을 붙인 새 이미지를 반환함 (입력 프레임은 바꾸지 않음)
// 결과 크기: 가로 frame.cols + panel_w, 세로 frame.rows. 프레임이 너무 낮으면 들어가는 줄까지만 그림
// now_sec: 지금 프레임의 영상 시간 (FrameData::timestamp_sec). 음수면 새 경고 강조를 하지 않음
cv::Mat drawAlertPanel(const cv::Mat& frame, const std::vector<AlertEvent>& history,
    const RenderOptions& options = RenderOptions(), double now_sec = -1.0);
