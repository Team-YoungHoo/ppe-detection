#include "alert/CaptureWriter.h"

#include <opencv2/imgcodecs.hpp>

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool isDigits(const std::string& s)
{
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

}  // namespace 끝

CaptureWriter::CaptureWriter(const AlertOptions& options, const std::string& source_name)
    : options_(options), source_name_(source_name.empty() ? "video" : source_name)
{
}

std::string CaptureWriter::sourceName(const std::string& input)
{
    if (isDigits(input)) return "camera" + input;

    // 경로 구분자 뒤의 이름에서 확장자를 뺌 (한글 경로도 바이트 단위로 처리해 깨지지 않게 함)
    const size_t slash = input.find_last_of("/\\");
    std::string name = slash == std::string::npos ? input : input.substr(slash + 1);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string::npos && dot > 0) name = name.substr(0, dot);

    std::string out;
    for (unsigned char c : name) {
        const bool ok = (c < 128 && std::isalnum(c)) || c == '_' || c == '-';
        // 한글 등 여러 바이트 글자는 글자마다 _ 하나로 줄임 (이어지는 바이트는 건너뜀)
        if ((c & 0xC0) == 0x80) continue;
        out += ok ? static_cast<char>(c) : '_';
    }
    return out.empty() ? "video" : out;
}

std::string CaptureWriter::fileName(const AlertEvent& event) const
{
    char time_text[32];
    std::snprintf(time_text, sizeof(time_text), "%.1f", event.time_sec);
    return source_name_ + "_" + time_text + "s_ID" + std::to_string(event.track_id) + "_" + event.item + ".jpg";
}

std::string CaptureWriter::save(const cv::Mat& frame, const AlertEvent& event) const
{
    const fs::path dir = fs::u8path(options_.capture_dir);
    const fs::path path = dir / fs::u8path(fileName(event));
    const std::string path_text = path.u8string();

    if (frame.empty()) {
        std::cerr << "[WARN] Capture save failed (empty frame): " << path_text << "\n";
        return "";
    }

    std::error_code ec;
    fs::create_directories(dir, ec);  // 이미 있으면 그대로 둠

    // cv::imwrite는 Windows에서 한글 경로를 열지 못하므로 메모리에 인코딩한 뒤 직접 씀
    std::vector<uchar> bytes;
    bool ok = false;
    try {
        ok = cv::imencode(".jpg", frame, bytes, { cv::IMWRITE_JPEG_QUALITY, options_.jpeg_quality });
    } catch (const cv::Exception&) {
        ok = false;
    }
    if (ok) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ok = static_cast<bool>(out);
    }
    if (!ok) {
        std::cerr << "[WARN] Capture save failed: " << path_text << "\n";
        return "";
    }
    return path_text;
}
