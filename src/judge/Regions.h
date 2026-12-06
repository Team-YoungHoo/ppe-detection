// JDG-01, 02 머리·상체 영역
//
// 키포인트 없이 사람 박스의 윗부분을 머리로 봄 (설계 3-2 선택지 A 기반)
// 나중에 키포인트 방식으로 바꿀 때는 이 파일의 함수를 교체함
// 좌표는 모두 원본 프레임 픽셀

#pragma once

#include "judge/JudgeOptions.h"

#include <opencv2/core.hpp>

#include <vector>

// 머리 영역. 안전모가 튀어나오는 만큼 사람 박스보다 위로 넓힘
// 누운 사람처럼 머리 위치를 믿을 수 없으면 사람 박스 전체를 돌려줌
cv::Rect2f headRegion(const cv::Rect2f& person, const JudgeOptions& options);

// JDG-02 상체 영역 (어깨~허리). 폭은 사람 박스와 같음
// 하반신이 안 보이는 사람은 박스 아래까지를 상체로 보고, 누운 사람은 사람 박스 전체를 돌려줌
// 두 영역 모두 사람 박스의 높이·너비가 0 이하이거나 NaN이면 빈 영역
cv::Rect2f torsoRegion(const cv::Rect2f& person, const JudgeOptions& options);

// 상체의 예상 중심. 조끼 박스 하나가 두 사람에게 똑같이 들어갈 때 가까운 쪽을 고르는 데 씀
cv::Point2f torsoCenter(const cv::Rect2f& person);

// 박스 a의 넓이 중 b와 겹치는 비율 (0~1). a의 넓이가 0 이하이거나 NaN이면 0
float coveredRatio(const cv::Rect2f& a, const cv::Rect2f& b);

// 머리가 보이는 상태인지 확인함. "안전모가 없으면 미착용" 규칙은 true일 때만 씀
// others: 이번 프레임에 탐지된 다른 사람들의 박스
bool headVisible(const cv::Rect2f& person, const std::vector<cv::Rect2f>& others,
    const cv::Size& frame, const JudgeOptions& options);
