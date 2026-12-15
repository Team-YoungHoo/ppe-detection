#include "config/Config.h"

#include <opencv2/core.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <sstream>

namespace {

// 설정 키 하나의 값 형식
enum class Kind { Int, Float, Double, Bool, String, Color };

// 설정 키 하나: 이름("섹션.키"), 형식, 필수 여부, AppConfig 안의 값 위치
struct Field {
    const char* key;
    Kind kind;
    bool required;
    void* (*ref)(AppConfig&);
};

#define PPE_FIELD(key, kind, required, member) \
    { key, Kind::kind, required, [](AppConfig& c) -> void* { return &c.member; } }

// 읽는 순서 = describe() 출력 순서
const Field kFields[] = {
    PPE_FIELD("input.path", String, true, pipeline.input),

    PPE_FIELD("model.onnx", String, true, model.onnx),
    PPE_FIELD("model.classes", String, true, model.classes),
    PPE_FIELD("model.meta", String, true, model.meta),
    PPE_FIELD("model.engine", String, true, model.engine),

    PPE_FIELD("detect.conf_person", Float, false, detect.conf_person),
    PPE_FIELD("detect.conf_helmet", Float, false, detect.conf_helmet),
    PPE_FIELD("detect.conf_vest", Float, false, detect.conf_vest),
    PPE_FIELD("detect.conf_no_helmet", Float, false, detect.conf_no_helmet),
    PPE_FIELD("detect.conf_no_vest", Float, false, detect.conf_no_vest),
    PPE_FIELD("detect.nms_iou", Float, false, detect.nms_iou),

    PPE_FIELD("pipeline.max_consecutive_fail", Int, false, pipeline.max_consecutive_fail),

    PPE_FIELD("track.start_id", Int, false, pipeline.track.start_id),
    PPE_FIELD("track.iou_threshold", Float, false, pipeline.track.iou_threshold),
    PPE_FIELD("track.min_hits", Int, false, pipeline.track.min_hits),
    PPE_FIELD("track.max_age", Int, false, pipeline.track.max_age),

    PPE_FIELD("judge.head_ratio", Float, false, pipeline.judge.head_ratio),
    PPE_FIELD("judge.head_ratio_wide", Float, false, pipeline.judge.head_ratio_wide),
    PPE_FIELD("judge.head_up_margin", Float, false, pipeline.judge.head_up_margin),
    PPE_FIELD("judge.wide_aspect", Float, false, pipeline.judge.wide_aspect),
    PPE_FIELD("judge.lying_aspect", Float, false, pipeline.judge.lying_aspect),
    PPE_FIELD("judge.assign_overlap", Float, false, pipeline.judge.assign_overlap),
    PPE_FIELD("judge.assign_tie", Float, false, pipeline.judge.assign_tie),
    PPE_FIELD("judge.min_person_h", Float, false, pipeline.judge.min_person_h),
    PPE_FIELD("judge.max_out_ratio", Float, false, pipeline.judge.max_out_ratio),
    PPE_FIELD("judge.edge_ratio", Float, false, pipeline.judge.edge_ratio),
    PPE_FIELD("judge.occlusion_ratio", Float, false, pipeline.judge.occlusion_ratio),
    PPE_FIELD("judge.missing_helmet_as_violation", Bool, false, pipeline.judge.missing_helmet_as_violation),
    PPE_FIELD("judge.window_frames", Int, false, pipeline.judge.window_frames),
    PPE_FIELD("judge.min_valid", Int, false, pipeline.judge.min_valid),
    PPE_FIELD("judge.enter_ratio", Double, false, pipeline.judge.enter_ratio),
    PPE_FIELD("judge.exit_ratio", Double, false, pipeline.judge.exit_ratio),
    PPE_FIELD("judge.persist_sec", Double, false, pipeline.judge.persist_sec),
    PPE_FIELD("judge.recover_sec", Double, false, pipeline.judge.recover_sec),

    PPE_FIELD("alert.banner_sec", Double, false, pipeline.alert.banner_sec),
    PPE_FIELD("alert.max_banners", Int, false, pipeline.alert.max_banners),
    PPE_FIELD("alert.capture_dir", String, false, pipeline.alert.capture_dir),
    PPE_FIELD("alert.jpeg_quality", Int, false, pipeline.alert.jpeg_quality),
    PPE_FIELD("alert.csv_path", String, false, pipeline.alert.csv_path),

    PPE_FIELD("ui.font_scale", Double, false, pipeline.render.font_scale),
    PPE_FIELD("ui.color_ok", Color, false, pipeline.render.color_ok),
    PPE_FIELD("ui.color_violation", Color, false, pipeline.render.color_violation),
    PPE_FIELD("ui.color_unknown", Color, false, pipeline.render.color_unknown),
    PPE_FIELD("ui.panel_w", Int, false, pipeline.render.panel_w),
    PPE_FIELD("ui.max_rows", Int, false, pipeline.render.max_rows),
    PPE_FIELD("ui.color_alert_helmet", Color, false, pipeline.render.color_alert_helmet),
    PPE_FIELD("ui.color_alert_vest", Color, false, pipeline.render.color_alert_vest),
    PPE_FIELD("ui.alert_highlight_sec", Double, false, pipeline.render.alert_highlight_sec),
    PPE_FIELD("ui.color_alert_new", Color, false, pipeline.render.color_alert_new),
};

#undef PPE_FIELD

// C++ 프로그램이 읽는 섹션. 이 안의 알 수 없는 키는 경고함
const char* const kCppSections[] = { "input", "model", "detect", "pipeline", "track", "judge", "alert", "ui" };
// Python 스크립트가 읽는 섹션. 경고 없이 건너뜀
const char* const kPythonSections[] = { "train", "eval", "compare" };

template <size_t N>
bool contains(const char* const (&names)[N], const std::string& name)
{
    for (const char* n : names) {
        if (name == n) return true;
    }
    return false;
}

const Field* findField(const std::string& key)
{
    for (const Field& f : kFields) {
        if (key == f.key) return &f;
    }
    return nullptr;
}

void appendKey(std::string& list, const std::string& key)
{
    list += (list.empty() ? "" : ", ") + key;
}

// "track.max_age"처럼 점으로 구분한 키의 값을 찾음
cv::FileNode findNode(const cv::FileStorage& fs, const std::string& key)
{
    const auto dot = key.find('.');
    const cv::FileNode section = fs[key.substr(0, dot)];
    if (!section.isMap()) return cv::FileNode();
    return section[key.substr(dot + 1)];
}

// --- 값 쓰기 (설정 파일과 CLI가 같이 씀) ---

bool setNumber(const Field& f, double value, AppConfig& config)
{
    if (!std::isfinite(value)) return false;
    void* p = f.ref(config);
    switch (f.kind) {
    case Kind::Int:
        if (value != std::floor(value) || std::abs(value) > 1e9) return false;
        *static_cast<int*>(p) = static_cast<int>(value);
        return true;
    case Kind::Float: *static_cast<float*>(p) = static_cast<float>(value); return true;
    case Kind::Double: *static_cast<double*>(p) = value; return true;
    default: return false;
    }
}

bool setText(const Field& f, const std::string& text, AppConfig& config)
{
    if (f.kind == Kind::String) {
        if (text.empty()) return false;
        *static_cast<std::string*>(f.ref(config)) = text;
        return true;
    }
    if (f.kind == Kind::Bool) {
        if (text != "true" && text != "false") return false;
        *static_cast<bool*>(f.ref(config)) = text == "true";
        return true;
    }
    return false;
}

bool setColor(const Field& f, const std::vector<double>& bgr, AppConfig& config)
{
    if (bgr.size() != 3) return false;
    for (const double v : bgr) {
        if (v != std::floor(v) || v < 0.0 || v > 255.0) return false;
    }
    *static_cast<cv::Scalar*>(f.ref(config)) = cv::Scalar(bgr[0], bgr[1], bgr[2]);
    return true;
}

std::string trim(const std::string& s)
{
    const auto begin = s.find_first_not_of(" \t");
    if (begin == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t");
    return s.substr(begin, end - begin + 1);
}

// cv::FileStorage는 따옴표 없는 글자 값 뒤의 주석("false  # 설명")을 값에 포함해 돌려줌
// YAML 규칙처럼 공백 뒤의 #부터 지움. 주석에 ':'가 있으면 값 자체가 비어 오므로 형식 오류가 됨
std::string stripComment(const std::string& text)
{
    for (size_t i = 1; i < text.size(); ++i) {
        if (text[i] == '#' && (text[i - 1] == ' ' || text[i - 1] == '\t')) return trim(text.substr(0, i));
    }
    return trim(text);
}

// 설정 파일의 값 하나를 읽음. 형식이 틀리면 false
bool readNode(const Field& f, const cv::FileNode& node, AppConfig& config)
{
    switch (f.kind) {
    case Kind::Int:
        return node.isInt() && setNumber(f, static_cast<int>(node), config);
    case Kind::Float:
    case Kind::Double:
        return (node.isInt() || node.isReal()) && setNumber(f, static_cast<double>(node), config);
    case Kind::Bool:
    case Kind::String:
        // 카메라 번호를 따옴표 없이 0으로 써도 받아들임
        if (f.kind == Kind::String && node.isInt()) {
            return setText(f, std::to_string(static_cast<int>(node)), config);
        }
        return node.isString() && setText(f, stripComment(static_cast<std::string>(node)), config);
    case Kind::Color: {
        if (!node.isSeq()) return false;
        std::vector<double> bgr;
        for (const auto& item : node) {
            if (!item.isInt()) return false;
            bgr.push_back(static_cast<int>(item));
        }
        return setColor(f, bgr, config);
    }
    }
    return false;
}

// 글자 전체가 숫자 하나일 때만 true
bool parseNumber(const std::string& text, double& value)
{
    const std::string t = trim(text);
    if (t.empty()) return false;
    char* end = nullptr;
    value = std::strtod(t.c_str(), &end);
    return end == t.c_str() + t.size();
}

// CLI 값 하나를 읽음. 색은 "b,g,r" 또는 "[b, g, r]"
bool readText(const Field& f, const std::string& text, AppConfig& config)
{
    switch (f.kind) {
    case Kind::Int:
    case Kind::Float:
    case Kind::Double: {
        double value = 0.0;
        return parseNumber(text, value) && setNumber(f, value, config);
    }
    case Kind::Bool:
    case Kind::String:
        return setText(f, f.kind == Kind::Bool ? trim(text) : text, config);
    case Kind::Color: {
        std::string t = trim(text);
        if (t.size() >= 2 && t.front() == '[' && t.back() == ']') t = t.substr(1, t.size() - 2);
        std::vector<double> bgr;
        std::stringstream ss(t);
        std::string part;
        while (std::getline(ss, part, ',')) {
            double v = 0.0;
            if (!parseNumber(part, v)) return false;
            bgr.push_back(v);
        }
        return setColor(f, bgr, config);
    }
    }
    return false;
}

std::string show(const Field& f, const AppConfig& config)
{
    // describe()는 읽기만 하므로 const를 풀어도 값이 바뀌지 않음
    const void* p = f.ref(const_cast<AppConfig&>(config));
    std::ostringstream out;
    switch (f.kind) {
    case Kind::Int: out << *static_cast<const int*>(p); break;
    case Kind::Float: out << *static_cast<const float*>(p); break;
    case Kind::Double: out << *static_cast<const double*>(p); break;
    case Kind::Bool: out << (*static_cast<const bool*>(p) ? "true" : "false"); break;
    case Kind::String: out << *static_cast<const std::string*>(p); break;
    case Kind::Color: {
        const cv::Scalar& c = *static_cast<const cv::Scalar*>(p);
        out << "[" << static_cast<int>(c[0]) << ", " << static_cast<int>(c[1]) << ", "
            << static_cast<int>(c[2]) << "]";
        break;
    }
    }
    return out.str();
}

}  // namespace 끝

namespace Config {

bool load(const std::string& path, AppConfig& out, std::string& error, std::vector<std::string>& warnings)
{
    warnings.clear();
    const std::string read_error = "Cannot read config file: " + path;

    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        error = read_error;
        return false;
    }
    cv::FileStorage fs;
    try {
        if (!fs.open(path, cv::FileStorage::READ) || !fs.root().isMap()) {
            error = read_error;
            return false;
        }
    } catch (const cv::Exception&) {
        error = read_error + " (invalid YAML format)";
        return false;
    }

    // 1. 아는 키를 읽음. 없는 키는 지금 값(코드 기본값)을 그대로 둠
    AppConfig config = out;
    std::string missing, invalid;
    for (const Field& f : kFields) {
        const cv::FileNode node = findNode(fs, f.key);
        if (node.isNone()) {
            if (f.required) appendKey(missing, f.key);
            continue;
        }
        if (!readNode(f, node, config)) appendKey(invalid, f.key);
    }

    // 2. 모르는 섹션·키는 경고하고 무시함 (Python 섹션은 건너뜀)
    for (const auto& section : fs.root()) {
        const std::string name = section.name();
        if (contains(kPythonSections, name)) continue;
        if (!contains(kCppSections, name)) {
            warnings.push_back("unknown config section ignored: " + name);
            continue;
        }
        if (!section.isMap()) {
            appendKey(invalid, name);
            continue;
        }
        for (const auto& item : section) {
            const std::string key = name + "." + item.name();
            if (findField(key) == nullptr) warnings.push_back("unknown config key ignored: " + key);
        }
    }

    if (!missing.empty()) {
        error = "missing config items: " + missing;
        return false;
    }
    if (!invalid.empty()) {
        error = "invalid config value: " + invalid;
        return false;
    }

    // 3. 값 범위 검사
    if (!validate(config, error)) return false;
    out = config;
    return true;
}

bool validate(const AppConfig& config, std::string& error)
{
    const ModelConfig& m = config.model;
    const DetectConfig& d = config.detect;
    const PipelineOptions& p = config.pipeline;
    const TrackerOptions& t = p.track;
    const RenderOptions& r = p.render;

    if (m.engine != "opencv" && m.engine != "ort-cpu" && m.engine != "ort-cuda") {
        error = "model.engine must be opencv, ort-cpu or ort-cuda";
    } else if (m.onnx.empty() || m.classes.empty() || m.meta.empty() || p.input.empty()) {
        error = "input.path, model.onnx, model.classes and model.meta must not be empty";
    } else if (!isValidConfThresholds(d.confThresholds(), static_cast<int>(d.confThresholds().size()))) {
        // 클래스 수가 모델과 맞는지는 모델을 불러온 뒤 setConfThresholds()가 확인함
        error = "detect.conf_* must be in [0, 1]";
    } else if (!isValidNmsIou(d.nms_iou)) {
        error = "detect.nms_iou must be in [0, 1]";
    } else if (p.max_consecutive_fail < 1) {
        error = "pipeline.max_consecutive_fail must be 1 or more";
    } else if (t.start_id < 0) {
        error = "track.start_id must be 0 or more";
    } else if (!(t.iou_threshold > 0.0f && t.iou_threshold <= 1.0f)) {
        error = "track.iou_threshold must be in (0, 1]";
    } else if (t.min_hits < 1 || t.max_age < 1) {
        error = "track.min_hits and track.max_age must be 1 or more";
    } else if (!(r.font_scale > 0.0) || !std::isfinite(r.font_scale)) {
        error = "ui.font_scale must be positive";
    } else if (r.panel_w < 1 || r.max_rows < 1) {
        error = "ui.panel_w and ui.max_rows must be 1 or more";
    } else if (!(r.alert_highlight_sec >= 0.0) || !std::isfinite(r.alert_highlight_sec)) {
        error = "ui.alert_highlight_sec must be 0 or more";
    } else {
        // 판단·경고 설정은 각 모듈의 검사를 그대로 씀
        return p.judge.validate(error) && p.alert.validate(error);
    }
    return false;
}

bool applyOverride(AppConfig& config, const std::string& key, const std::string& value, std::string& error)
{
    const Field* f = findField(key);
    if (f == nullptr) {
        error = "unknown config key: " + key;
        return false;
    }
    if (!readText(*f, value, config)) {
        error = "invalid config value: " + key + "=" + value;
        return false;
    }
    return true;
}

std::vector<std::string> describe(const AppConfig& config)
{
    std::vector<std::string> lines;
    for (const Field& f : kFields) {
        lines.push_back(std::string(f.key) + " = " + show(f, config));
    }
    return lines;
}

}  // namespace Config
