// VIN-01 녹화된 영상 파일 또는 실시간 카메라를 프레임 단위로 읽음
// 모든 프레임에 frame_idx와 timestamp_sec를 붙임
//   파일  : timestamp_sec = frame_idx / fps (영상 시간)
//           벽시계가 아니라 영상 시간을 쓰므로 처리 속도가 달라도 지속 시간 결과는 같음
//   카메라: timestamp_sec = 첫 프레임을 받은 뒤 실제로 지난 시간
//           프레임 간격이 일정하지 않고 처리가 느리면 프레임을 놓치므로 frame_idx / fps가 실제 시간과 어긋남

#pragma once

#include "common/Types.h"

#include <opencv2/videoio.hpp>

#include <chrono>
#include <string>

class VideoSource {
public:
    // input이 숫자로만 되어 있으면(예: "0") 카메라 번호, 그 외에는 영상 파일 경로로 봄
    // 열 수 없으면 false 반환 & 호출한 쪽에서 종료 코드 2로 끝냄
    // start_frame: 처음 읽을 프레임 번호 (input.start_frame, 기본값 0)
    // frame_skip : 한 장 읽을 때마다 건너뛸 프레임 수 (input.frame_skip, 0이면 전부 읽음)
    // 카메라에서는 start_frame과 frame_skip을 쓰지 않음
    bool open(const std::string& input, int start_frame = 0, int frame_skip = 0);

    // 다음 프레임을 읽음. 영상이 끝났거나 빈 프레임이면 false를 반환
    // (손상된 영상과 정상 종료는 구분하지 않음)
    // 카메라는 몇 번 다시 읽어 보고, 그래도 못 읽으면 false를 반환
    // 프레임마다 픽셀을 따로 가지므로, 보관한 FrameData는 next() 후에도 유효함
    bool next(FrameData& out);

    bool isCamera() const { return is_camera_; }
    double fps() const { return fps_; }              // 카메라에서는 장치가 알려 준 값이며 모르면 0
    int frameCount() const { return frame_count_; }  // 파일 정보 기준이라 근사값일 수 있음. 카메라는 0
    int width() const { return width_; }
    int height() const { return height_; }

    // 숫자로만 된 입력이면 카메라 번호를 index에 넣고 true 반환
    static bool parseCameraIndex(const std::string& input, int& index);

private:
    using Clock = std::chrono::steady_clock;

    bool openCamera(int index);
    bool readCamera(cv::Mat& frame);
    bool openFile(const std::string& path, int start_frame, int frame_skip);
    bool nextCamera(FrameData& out);

    cv::VideoCapture cap_;
    bool is_camera_ = false;
    Clock::time_point camera_start_;  // 카메라 첫 프레임을 받은 시각
    double fps_ = 0.0;
    int frame_count_ = 0;
    int width_ = 0;
    int height_ = 0;
    int next_idx_ = 0;
    int frame_skip_ = 0;
};
