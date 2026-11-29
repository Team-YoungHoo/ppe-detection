#include "io/VideoSource.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>

namespace {
const double kFallbackFps = 30.0;  // VIN-01: 파일에서 올바른 fps를 읽지 못했을 때 쓰는 값
const int kCameraReadTries = 5;    // 카메라가 잠깐 프레임을 못 줄 때 읽어 보는 횟수
}

bool VideoSource::parseCameraIndex(const std::string& input, int& index)
{
    // from_chars는 "-1"도 숫자로 읽으므로 숫자 글자만 있는지 먼저 확인함
    if (input.empty() || !std::all_of(input.begin(), input.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return false;
    }
    int value = 0;
    const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    if (result.ec != std::errc()) return false;  // int 범위를 넘는 숫자
    index = value;
    return true;
}

bool VideoSource::open(const std::string& input, int start_frame, int frame_skip)
{
    cap_.release();
    is_camera_ = false;
    fps_ = 0.0;
    frame_count_ = width_ = height_ = 0;
    next_idx_ = frame_skip_ = 0;

    int camera_index = 0;
    if (!parseCameraIndex(input, camera_index)) return openFile(input, start_frame, frame_skip);

    if (start_frame != 0 || frame_skip != 0) {
        std::cerr << "[WARN] start_frame and frame_skip are ignored for camera input\n";
    }
    return openCamera(camera_index);
}

bool VideoSource::openCamera(int index)
{
    bool opened = false;
#ifdef _WIN32
    // Windows 기본 방식(MSMF)은 카메라를 여는 데 오래 걸리는 PC가 있어 DirectShow를 먼저 씀
    opened = cap_.open(index, cv::CAP_DSHOW) && cap_.isOpened();
#endif
    if (!opened) opened = cap_.open(index, cv::CAP_ANY) && cap_.isOpened();
    if (opened) cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);  // 지원하는 장치에서는 밀린 프레임을 쌓지 않음

    // 권한이 막혀 있거나 다른 프로그램이 쓰는 중이면 열리기만 하고 프레임이 안 올 수 있어 한 장 읽어 봄
    cv::Mat frame;
    if (!opened || !readCamera(frame)) {
        // Log.h(SYS-04)가 준비되면 교체
        std::cerr << "[ERROR] Cannot open camera: " << index << "\n";
        cap_.release();
        return false;
    }

    is_camera_ = true;
    width_ = frame.cols;
    height_ = frame.rows;
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    // 카메라는 시간 계산에 fps를 쓰지 않으므로, 모르면 임의의 값을 넣지 않고 0으로 둠
    if (!std::isfinite(fps_) || fps_ < 0.0) fps_ = 0.0;

    std::cout << "[INFO] Camera: " << index << " (" << width_ << "x" << height_ << ", fps ";
    if (fps_ > 0.0) std::cout << fps_ << ")\n";
    else std::cout << "unknown)\n";
    return true;
}

bool VideoSource::readCamera(cv::Mat& frame)
{
    for (int i = 0; i < kCameraReadTries; ++i) {
        if (cap_.read(frame) && !frame.empty()) return true;
    }
    return false;
}

bool VideoSource::openFile(const std::string& path, int start_frame, int frame_skip)
{
    if (!cap_.open(path) || !cap_.isOpened()) {
        // Log.h(SYS-04)가 준비되면 교체
        std::cerr << "[ERROR] Cannot open video: " << path << "\n";
        return false;
    }

    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps_) || fps_ <= 0.0) {
        std::cerr << "[WARN] Cannot read video fps, assuming " << kFallbackFps << "\n";
        fps_ = kFallbackFps;
    }
    frame_count_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_COUNT));
    width_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
    height_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));

    std::cout << "[INFO] Video: " << path << " (" << width_ << "x" << height_ << ", " << fps_
        << " fps, " << frame_count_ << " frames)\n";

    next_idx_ = std::max(0, start_frame);
    frame_skip_ = std::max(0, frame_skip);

    // grab()으로 한 장씩 넘김
    // 압축 영상에서 CAP_PROP_POS_FRAMES로 이동하면 엉뚱한 프레임에 도착해 이후 시간이 전부 밀릴 수 있음
    for (int i = 0; i < next_idx_; ++i) {
        if (!cap_.grab()) break;  // 영상 끝을 넘어가면 첫 next()가 false를 반환
    }
    return true;
}

bool VideoSource::next(FrameData& out)
{
    if (!cap_.isOpened()) return false;
    if (is_camera_) return nextCamera(out);

    // 매번 새 Mat을 씀
    // read()가 받은 버퍼를 재사용하면 뒤 모듈이 아직 들고 있는 프레임을 덮어쓸 수 있음
    cv::Mat frame;
    if (!cap_.read(frame) || frame.empty()) return false;

    out.frame = frame;
    out.frame_idx = next_idx_;
    out.timestamp_sec = next_idx_ / fps_;

    for (int i = 0; i < frame_skip_; ++i) {
        if (!cap_.grab()) break;  // 영상 끝은 다음 read()가 알려 줌
    }
    next_idx_ += 1 + frame_skip_;
    return true;
}

bool VideoSource::nextCamera(FrameData& out)
{
    cv::Mat frame;  // 파일과 같은 이유로 매번 새 Mat을 씀
    if (!readCamera(frame)) {
        std::cerr << "[ERROR] Cannot read from camera\n";
        return false;
    }

    const Clock::time_point now = Clock::now();  // 프레임을 받은 직후에 잼
    if (next_idx_ == 0) camera_start_ = now;

    out.frame = frame;
    out.frame_idx = next_idx_++;
    out.timestamp_sec = std::chrono::duration<double>(now - camera_start_).count();
    return true;
}
