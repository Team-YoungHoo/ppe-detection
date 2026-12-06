#include "alert/EventLogger.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

namespace {

std::string csvField(const std::string& value)
{
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string out = "\"";
    for (char c : value) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}

std::string fixed(double value, int digits)
{
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", digits, value);
    return text;
}

}  // namespace 끝

EventLogger::EventLogger(const AlertOptions& options, const std::string& video_file)
    : options_(options), video_file_(video_file)
{
}

EventLogger::~EventLogger()
{
    close();
}

std::string EventLogger::header()
{
    return "event_id,video_file,frame_idx,time_sec,track_id,item,not_wearing_ratio,capture_path";
}

std::string EventLogger::row(const AlertEvent& event, const std::string& capture_path) const
{
    return std::to_string(event.event_id) + "," + csvField(video_file_) + "," + std::to_string(event.frame_idx)
        + "," + fixed(event.time_sec, 3) + "," + std::to_string(event.track_id) + "," + csvField(event.item) + ","
        + fixed(event.ratio, 3) + "," + csvField(capture_path);
}

bool EventLogger::log(const AlertEvent& event, const std::string& capture_path)
{
    pending_.push_back(row(event, capture_path));
    return flushPending();
}

bool EventLogger::close()
{
    if (pending_.empty()) return true;
    const bool ok = flushPending();
    if (!ok) {
        std::cerr << "[ERROR] " << pending_.size() << " alert record(s) could not be saved to "
                  << options_.csv_path << "\n";
    }
    return ok;
}

bool EventLogger::flushPending()
{
    if (pending_.empty()) return true;

    const fs::path path = fs::u8path(options_.csv_path);
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);

    // 새 파일이거나 비어 있으면 헤더부터 씀
    const bool need_header = !fs::exists(path, ec) || fs::file_size(path, ec) == 0;
    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (!out) {
        if (!reported_) {
            std::cerr << "[ERROR] Cannot open alert log: " << options_.csv_path
                      << " (records are kept in memory and saved again later)\n";
            reported_ = true;
        }
        return false;
    }
    if (need_header) out << header() << '\n';
    for (const std::string& line : pending_) out << line << '\n';
    out.flush();
    if (!out) return false;

    pending_.clear();
    reported_ = false;
    return true;
}
