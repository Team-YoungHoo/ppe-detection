// 관리자 모니터링 화면 그리기 (UI-02, UI-04)
//
// UI-04 CONFIRMED 작업자의 박스를 그리고 박스 왼쪽 위에 "ID n"을 씀
//   TENTATIVE(아직 확정 전)·LOST(놓친 상태) 트랙은 그리지 않음
//   박스 위쪽에 글자 공간이 없으면(화면 위 끝에 붙은 박스) 박스 안쪽 위에 씀
// 박스 색은 UI-02(착용 상태 색)가 연결되기 전까지 '상태 모름' 색(회색)을 씀
// 좌표는 모두 원본 프레임 픽셀

#pragma once

#include "common/Types.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// 설정값 (configs/default.yaml의 ui: 섹션과 같은 기본값)
struct RenderOptions {
    double font_scale = 0.6;                               // ui.font_scale
    cv::Scalar color_unknown = cv::Scalar(160, 160, 160);  // ui.color_unknown (BGR, 회색)
};

// "ID n" 글자를 만듦. 예: "ID 3"
std::string workerLabel(int track_id);

// 박스에 붙일 "ID n" 글자 배경의 위치를 계산함 (그리지는 않음)
// 박스 위쪽에 놓고, 공간이 없으면 박스 안쪽으로 내림. 가로는 화면 안으로 맞춤
cv::Rect workerLabelRect(const cv::Rect2f& box, const std::string& label, const cv::Size& frame,
    const RenderOptions& options);

// CONFIRMED 트랙의 박스와 ID를 그린 복사본을 반환함 (입력 프레임은 바꾸지 않음)
// 박스가 화면 밖으로 나가면 화면 안으로 잘라서 그리고, 완전히 밖이면 그리지 않음
cv::Mat drawWorkers(const cv::Mat& frame, const std::vector<TrackState>& tracks,
    const RenderOptions& options = RenderOptions());
