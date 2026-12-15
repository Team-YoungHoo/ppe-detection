// SYS-03 단위 테스트 (src/config/Config)
//
// 사용법: test_config
// 저장소의 configs/default.yaml과 코드로 만든 yaml 파일로 설정 읽기·검사·덮어쓰기를 검사함
// 임시 폴더에 ppe_test_config 폴더를 만들었다가 끝나면 지움

#include "config/Config.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

bool anyContains(const std::vector<std::string>& lines, const std::string& part)
{
    return std::any_of(lines.begin(), lines.end(), [&](const std::string& s) { return contains(s, part); });
}

fs::path testDir()
{
    return fs::temp_directory_path() / "ppe_test_config";
}

// OpenCV가 읽으려면 맨 위에 YAML 헤더가 있어야 함
const std::string kHeader = "%YAML 1.1\n---\n";

// 필수 키만 있는 설정
const std::string kRequired =
    "input:\n"
    "  path: video.mp4\n"
    "model:\n"
    "  onnx: m/best.onnx\n"
    "  classes: m/classes.txt\n"
    "  meta: m/model.yaml\n"
    "  engine: opencv\n";

std::string writeYaml(const std::string& name, const std::string& text)
{
    const fs::path path = testDir() / name;
    std::ofstream(path, std::ios::binary) << text;
    return path.string();
}

struct Result {
    bool ok = false;
    AppConfig config;
    std::string error;
    std::vector<std::string> warnings;
};

Result loadText(const std::string& name, const std::string& text)
{
    Result r;
    r.ok = Config::load(writeYaml(name, text), r.config, r.error, r.warnings);
    return r;
}

// 1. 저장소의 default.yaml = 코드 기본값
void testDefaultFile()
{
    const std::string path = std::string(PPE_SOURCE_DIR) + "/configs/default.yaml";
    AppConfig loaded;
    std::string error;
    std::vector<std::string> warnings;
    const bool ok = Config::load(path, loaded, error, warnings);
    check(ok, "default.yaml: loads (" + error + ")");
    check(warnings.empty(), "default.yaml: no warnings (train/eval/compare skipped)");
    for (const std::string& w : warnings) std::cout << "  warning: " << w << "\n";

    // 코드 기본값에 yaml에만 있는 경로·엔진을 채우면 모든 키의 값이 같아야 함
    AppConfig expected;
    expected.pipeline.input = "0";
    expected.model.onnx = "models/best.onnx";
    expected.model.classes = "models/classes.txt";
    expected.model.meta = "models/model.yaml";
    expected.model.engine = "opencv";
    const auto want = Config::describe(expected);
    const auto got = Config::describe(loaded);
    check(want == got, "default.yaml: every value equals the code default");
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
        if (want[i] != got[i]) std::cout << "  code: " << want[i] << " / yaml: " << got[i] << "\n";
    }
}

// 2. 읽지 못하는 파일 -> "Cannot read config file", out은 그대로
void testUnreadable()
{
    AppConfig config;
    config.pipeline.input = "keep";
    std::string error;
    std::vector<std::string> warnings;
    const bool ok = Config::load((testDir() / "none.yaml").string(), config, error, warnings);
    check(!ok && contains(error, "Cannot read config file"), "missing file: Cannot read config file");
    check(config.pipeline.input == "keep", "missing file: config unchanged");

    Result r = loadText("broken.yaml", kHeader + "judge: [1, 2\n  enter_ratio: : :\n");
    check(!r.ok && contains(r.error, "Cannot read config file"), "invalid YAML: Cannot read config file");

    r = loadText("no_header.yaml", kRequired);
    check(!r.ok && contains(r.error, "Cannot read config file"), "no YAML header: Cannot read config file");
}

// 3. 필수 키만 있으면 나머지는 코드 기본값
void testRequiredOnly()
{
    const Result r = loadText("required.yaml", kHeader + kRequired);
    check(r.ok, "required keys only: loads (" + r.error + ")");
    check(r.config.pipeline.input == "video.mp4" && r.config.model.onnx == "m/best.onnx"
        && r.config.model.engine == "opencv", "required keys only: paths and engine read");
    AppConfig defaults;
    check(r.config.pipeline.judge.enter_ratio == defaults.pipeline.judge.enter_ratio
        && r.config.pipeline.track.max_age == defaults.pipeline.track.max_age
        && r.config.pipeline.alert.csv_path == defaults.pipeline.alert.csv_path
        && r.config.pipeline.render.color_ok == defaults.pipeline.render.color_ok,
        "required keys only: other values keep code defaults");
}

// 4. 필수 키 누락, 형식 오류, 값 범위 오류 -> 실패 (종료 코드 4는 호출한 쪽에서)
void testErrors()
{
    Result r = loadText("no_engine.yaml", kHeader +
        "input:\n  path: a.mp4\nmodel:\n  onnx: a\n  classes: b\n  meta: c\n");
    check(!r.ok && contains(r.error, "missing") && contains(r.error, "model.engine"), "missing model.engine");

    r = loadText("type.yaml", kHeader + kRequired + "track:\n  max_age: abc\n");
    check(!r.ok && contains(r.error, "track.max_age"), "string for int: invalid track.max_age");

    r = loadText("int_real.yaml", kHeader + kRequired + "track:\n  min_hits: 2.5\n");
    check(!r.ok && contains(r.error, "track.min_hits"), "real for int: invalid track.min_hits");

    r = loadText("bool.yaml", kHeader + kRequired + "judge:\n  missing_helmet_as_violation: yes\n");
    check(!r.ok && contains(r.error, "judge.missing_helmet_as_violation"), "bool other than true/false: invalid");

    r = loadText("ratio.yaml", kHeader + kRequired + "judge:\n  enter_ratio: 1.5\n");
    check(!r.ok && !r.error.empty(), "judge.enter_ratio 1.5: rejected (" + r.error + ")");

    r = loadText("quality.yaml", kHeader + kRequired + "alert:\n  jpeg_quality: 101\n");
    check(!r.ok && contains(r.error, "jpeg_quality"), "alert.jpeg_quality 101: rejected");

    r = loadText("iou.yaml", kHeader + kRequired + "track:\n  iou_threshold: 0\n");
    check(!r.ok && contains(r.error, "track.iou_threshold"), "track.iou_threshold 0: rejected");

    r = loadText("engine.yaml", kHeader + "input:\n  path: a\nmodel:\n  onnx: a\n  classes: b\n  meta: c\n"
        "  engine: tensorrt\n");
    check(!r.ok && contains(r.error, "model.engine"), "unknown engine: rejected");

    r = loadText("color_len.yaml", kHeader + kRequired + "ui:\n  color_ok: [1, 2]\n");
    check(!r.ok && contains(r.error, "ui.color_ok"), "color with 2 values: invalid");

    r = loadText("color_range.yaml", kHeader + kRequired + "ui:\n  color_ok: [0, 0, 300]\n");
    check(!r.ok && contains(r.error, "ui.color_ok"), "color value 300: invalid");

    r = loadText("section.yaml", kHeader + kRequired + "judge: 3\n");
    check(!r.ok && contains(r.error, "judge"), "judge section is not a map: invalid");

    r = loadText("conf.yaml", kHeader + kRequired + "detect:\n  conf_no_helmet: 1.5\n");
    check(!r.ok && contains(r.error, "detect.conf"), "detect.conf_no_helmet 1.5: rejected");

    r = loadText("nms.yaml", kHeader + kRequired + "detect:\n  nms_iou: -0.1\n");
    check(!r.ok && contains(r.error, "detect.nms_iou"), "detect.nms_iou -0.1: rejected");

    r = loadText("conf_type.yaml", kHeader + kRequired + "detect:\n  conf_person: high\n");
    check(!r.ok && contains(r.error, "detect.conf_person"), "detect.conf_person not a number: invalid");
}

// 5. 값 읽기: 색, 참·거짓, 숫자로 쓴 카메라 번호
void testValues()
{
    const Result r = loadText("values.yaml", kHeader +
        "input:\n  path: 1\n"
        "model:\n  onnx: a\n  classes: b\n  meta: c\n  engine: ort-cpu   # comment\n"
        "judge:\n  missing_helmet_as_violation: true  # comment\n  enter_ratio: 0.8\n  min_person_h: 60\n"
        "ui:\n  color_ok: [1, 2, 3]\n");
    check(r.ok, "values: loads (" + r.error + ")");
    check(r.config.pipeline.input == "1", "input.path written as number 1 -> \"1\" (camera)");
    check(r.config.model.engine == "ort-cpu", "string with trailing comment: comment removed");
    check(r.config.pipeline.judge.missing_helmet_as_violation, "bool with trailing comment: true");
    check(r.config.pipeline.judge.enter_ratio == 0.8, "double 0.8");
    check(r.config.pipeline.judge.min_person_h == 60.0f, "float written as int 60");
    check(r.config.pipeline.render.color_ok == cv::Scalar(1, 2, 3), "color [1, 2, 3] -> BGR (1, 2, 3)");

    // DET-03, DET-04. 쓰지 않은 클래스는 기본값, 순서는 classes.txt와 같음
    const Result d = loadText("detect.yaml", kHeader + kRequired +
        "detect:\n  conf_helmet: 0.3\n  conf_no_helmet: 0.4\n  conf_no_vest: 0\n  nms_iou: 0.5\n");
    check(d.ok, "detect: loads (" + d.error + ")");
    const std::vector<float> expected_conf = { kDefaultConfThreshold, 0.3f, kDefaultConfThreshold, 0.4f, 0.0f };
    check(d.config.detect.confThresholds() == expected_conf,
        "detect: thresholds in class order (person, helmet, vest, no-helmet, no-vest)");
    check(d.config.detect.nms_iou == 0.5f, "detect.nms_iou 0.5");
    check(d.warnings.empty(), "detect section: no warnings");
}

// 6. 모르는 키·섹션은 경고 후 무시, Python 섹션은 경고 없음
void testWarnings()
{
    Result r = loadText("unknown.yaml", kHeader + kRequired +
        "judge:\n  enter_ratio: 0.75\n  foo: 1\n"
        "camera:\n  fps: 30\n");
    check(r.ok, "unknown key: still loads");
    check(r.config.pipeline.judge.enter_ratio == 0.75, "unknown key: known keys still read");
    check(anyContains(r.warnings, "judge.foo"), "unknown key judge.foo: warning");
    check(anyContains(r.warnings, "camera"), "unknown section camera: warning");

    r = loadText("python.yaml", kHeader + kRequired +
        "train:\n  epochs: 100\n  anything: [a, b]\n"
        "eval:\n  iou_thr: 0.5\n"
        "compare:\n  warmup: 10\n");
    check(r.ok && r.warnings.empty(), "train/eval/compare: no warnings");
}

// 7. CLI 덮어쓰기 (SYS-04에서 사용)
void testOverride()
{
    AppConfig c;
    std::string error;
    check(Config::applyOverride(c, "judge.enter_ratio", "0.8", error) && c.pipeline.judge.enter_ratio == 0.8,
        "override judge.enter_ratio=0.8");
    check(Config::applyOverride(c, "input.path", "C:/videos/site 1.mp4", error)
        && c.pipeline.input == "C:/videos/site 1.mp4", "override input.path with space and colon");
    check(Config::applyOverride(c, "ui.color_ok", "1,2,3", error)
        && c.pipeline.render.color_ok == cv::Scalar(1, 2, 3), "override color b,g,r");
    check(Config::applyOverride(c, "ui.color_ok", "[4, 5, 6]", error)
        && c.pipeline.render.color_ok == cv::Scalar(4, 5, 6), "override color [b, g, r]");
    check(Config::applyOverride(c, "judge.missing_helmet_as_violation", "true", error)
        && c.pipeline.judge.missing_helmet_as_violation, "override bool true");

    check(!Config::applyOverride(c, "judge.foo", "1", error) && contains(error, "judge.foo"),
        "override unknown key: rejected");
    check(!Config::applyOverride(c, "track.max_age", "abc", error) && c.pipeline.track.max_age == 30,
        "override invalid number: rejected, value unchanged");
    check(!Config::applyOverride(c, "track.max_age", "2.5", error), "override real for int: rejected");
    check(!Config::applyOverride(c, "ui.color_ok", "1,2", error)
        && c.pipeline.render.color_ok == cv::Scalar(4, 5, 6), "override bad color: rejected, value unchanged");

    // 형식은 맞지만 범위를 벗어난 값은 validate()에서 걸러짐
    AppConfig valid;
    valid.model = { "a", "b", "c", "opencv" };
    valid.pipeline.input = "0";
    check(Config::validate(valid, error), "validate: valid config passes (" + error + ")");
    check(Config::applyOverride(valid, "judge.enter_ratio", "1.5", error) && !Config::validate(valid, error),
        "override enter_ratio=1.5: validate fails");

    AppConfig detect;
    detect.model = { "a", "b", "c", "opencv" };
    detect.pipeline.input = "0";
    check(Config::applyOverride(detect, "detect.conf_no_vest", "0.35", error)
        && detect.detect.conf_no_vest == 0.35f && Config::validate(detect, error),
        "override detect.conf_no_vest=0.35");
    check(Config::applyOverride(detect, "detect.nms_iou", "1.2", error) && !Config::validate(detect, error)
        && contains(error, "detect.nms_iou"), "override detect.nms_iou=1.2: validate fails");
}

// 8. 설정값 출력 (실험 재현용)
void testDescribe()
{
    AppConfig c;
    const auto lines = Config::describe(c);
    check(anyContains(lines, "judge.enter_ratio = 0.7"), "describe: judge.enter_ratio = 0.7");
    check(anyContains(lines, "ui.color_ok = [0, 200, 0]"), "describe: color as [b, g, r]");
    check(anyContains(lines, "judge.missing_helmet_as_violation = false"), "describe: bool as false");
    check(anyContains(lines, "alert.csv_path = output/events.csv"), "describe: string as is");
}

}  // namespace 끝

int main()
{
    std::error_code ec;
    fs::remove_all(testDir(), ec);
    fs::create_directories(testDir(), ec);

    testDefaultFile();
    testUnreadable();
    testRequiredOnly();
    testErrors();
    testValues();
    testWarnings();
    testOverride();
    testDescribe();

    fs::remove_all(testDir(), ec);

    if (g_failed > 0) {
        std::cout << g_failed << " FAILED\n";
        return 1;
    }
    std::cout << "ALL PASSED\n";
    return 0;
}
