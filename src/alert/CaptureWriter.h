// ALM-02 캡처 이미지 저장
//
// 경고가 난 순간의 프레임을 JPEG로 저장함
// 파일명: {영상이름}_{time_sec(소수 1자리)}s_ID{track_id}_{item}.jpg  예) site1_12.3s_ID4_helmet.jpg
// 저장에 실패해도 처리는 계속하고, 빈 경로를 반환해 기록(ALM-03)의 capture_path를 비워 둠

#pragma once

#include "alert/AlertOptions.h"
#include "common/Types.h"

#include <opencv2/core.hpp>

#include <string>

class CaptureWriter {
public:
    // source_name: 파일명 앞에 붙일 영상 이름 (sourceName()으로 만든 값)
    CaptureWriter(const AlertOptions& options, const std::string& source_name);

    // 저장한 파일 경로(UTF-8)를 반환함. 실패하면 경고를 출력하고 빈 문자열
    // frame에는 박스·ID가 그려진 화면을 넘기는 것을 권장함 (명세 ALM-02 입력값)
    std::string save(const cv::Mat& frame, const AlertEvent& event) const;

    // 입력 경로로 영상 이름을 만듦. 영어·숫자·_·- 외의 글자는 _로 바꿈
    // "C:/videos/site 1.mp4" -> "site_1", 카메라 번호 "0" -> "camera0"
    static std::string sourceName(const std::string& input);

    // 파일명만 만듦 (저장하지 않음)
    std::string fileName(const AlertEvent& event) const;

private:
    AlertOptions options_;
    std::string source_name_;
};
