// SYS-05 Pipeline 뼈대 테스트 (src/pipeline/Pipeline)
//
// 사용법:
//   test_pipeline                             코드로 만든 테스트 영상으로 창 없이 검사
//   test_pipeline --play <영상>               실제 영상을 창으로 끝까지 처리
//   test_pipeline --play <영상> --no-display  실제 영상을 창 없이 끝까지 처리
//                                             영상을 열 수 없으면 종료 코드 2
//   test_pipeline --detect <opencv|ort-cpu|ort-cuda> <best.onnx> <classes.txt> <model.yaml> <영상>
//                 [--debug-draw] [--no-display] [--track-log <csv>] [--judge-log <csv>] [--missing-helmet]
//                                             --judge-log: 프레임별 착용 판단과 상태를 CSV로 저장
//                                             --missing-helmet: 안전모 미검출 규칙을 켬 (비교용, 기본은 꺼짐)
//                                             --track-log: 프레임별 트랙(frame,id,state,x,y,w,h)을 CSV로 저장
//                                             실제 모델로 탐지까지 처리. 모델 로드 실패는 종료 코드 3

#include "detect/OpenCvDnnDetector.h"
#include "pipeline/Pipeline.h"

#ifdef PPE_WITH_ORT
#include "detect/OrtDetector.h"
#endif

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

// 정해 둔 프레임에서 실패하는 가짜 탐지기. 모델 없이 파이프라인 동작만 검사함
class FakeDetector : public IDetector {
public:
    explicit FakeDetector(std::function<bool(int)> fail_at) : fail_at_(std::move(fail_at)) {}

    bool load(const std::string&, const std::string&, const ModelMeta&, std::string&) override { return true; }

    std::vector<Detection> detect(const cv::Mat& blob, const LetterboxInfo& info) override
    {
        const int call = calls++;
        valid_input = valid_input && blob.dims == 4 && blob.size[1] == 3 && blob.size[2] == 640
            && info.orig_w == 160 && info.orig_h == 120;
        if (fail_at_(call)) throw std::runtime_error("fake failure");
        return { Detection{ 0, 0.9f, cv::Rect2f(10.0f, 10.0f, 40.0f, 40.0f) } };
    }

    bool setConfThresholds(const std::vector<float>&, std::string&) override { return true; }
    bool setNmsIou(float, std::string&) override { return true; }
    const std::vector<std::string>& classNames() const override { return names_; }

    int calls = 0;
    bool valid_input = true;

private:
    std::function<bool(int)> fail_at_;
    std::vector<std::string> names_ = { "person" };
};

const int kFrames = 30;

int g_failed = 0;

void check(bool ok, const std::string& name)
{
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    if (!ok) ++g_failed;
}

bool writeVideo(const std::string& path)
{
    cv::VideoWriter writer(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 10.0, cv::Size(160, 120));
    if (!writer.isOpened()) return false;
    for (int i = 0; i < kFrames; ++i) {
        const int v = 10 + i * 8;
        writer.write(cv::Mat(120, 160, CV_8UC3, cv::Scalar(v, v, v)));
    }
    return true;
}

// 테스트가 만든 캡처·CSV를 저장소의 output/이 아닌 임시 폴더에 둠
const std::filesystem::path& alertDir()
{
    static const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ppe_test_pipeline_output";
    return dir;
}

PipelineOptions noDisplay(const std::string& path)
{
    PipelineOptions options;
    options.input = path;
    options.display = false;
    options.alert.capture_dir = (alertDir() / "captures").u8string();
    options.alert.csv_path = (alertDir() / "events.csv").u8string();
    return options;
}

// CSV 줄 수 (헤더 포함). 파일이 없으면 0
int countLines(const std::filesystem::path& path)
{
    std::ifstream in(path);
    int lines = 0;
    for (std::string line; std::getline(in, line);) ++lines;
    return lines;
}

int countFiles(const std::filesystem::path& dir)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return 0;
    int files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) files += entry.is_regular_file() ? 1 : 0;
    return files;
}

void testBadPath()
{
    Pipeline pipeline(noDisplay("no_such_video.mp4"));
    check(pipeline.run() == 2, "missing file: exit code 2");
    check(pipeline.processedFrames() == 0, "missing file: no frame is processed");
}

void testRun(const std::string& path)
{
    Pipeline pipeline(noDisplay(path));
    check(pipeline.run() == 0, "valid video: exit code 0");
    check(pipeline.processedFrames() == kFrames, "valid video: all frames are processed");

    check(pipeline.run() == 0 && pipeline.processedFrames() == kFrames,
        "second run: frame count starts again");
}

void testDetector(const std::string& path)
{
    {
        FakeDetector detector([](int) { return false; });
        PipelineOptions options = noDisplay(path);
        options.detector = &detector;
        Pipeline pipeline(options);
        check(pipeline.run() == 0 && pipeline.processedFrames() == kFrames && pipeline.failedFrames() == 0,
            "detector: all frames are processed");
        check(detector.calls == kFrames, "detector: called once per frame");
        check(detector.valid_input, "detector: receives blob and original frame size");
        check(pipeline.createdTracks() == 1 && pipeline.confirmedTracks() == 1,
            "tracker: one still person keeps one track id");
    }
    {
        FakeDetector detector([](int call) { return call < 5; });
        PipelineOptions options = noDisplay(path);
        options.detector = &detector;
        Pipeline pipeline(options);
        check(pipeline.run() == 0 && pipeline.processedFrames() == kFrames - 5 && pipeline.failedFrames() == 5,
            "failure: failed frames are skipped");
    }
    {
        FakeDetector detector([](int call) { return call % 2 == 0; });
        PipelineOptions options = noDisplay(path);
        options.detector = &detector;
        options.max_consecutive_fail = 2;
        Pipeline pipeline(options);
        check(pipeline.run() == 0 && detector.calls == kFrames, "failure: success resets the failure count");
    }
    {
        FakeDetector detector([](int) { return true; });
        PipelineOptions options = noDisplay(path);
        options.detector = &detector;
        options.max_consecutive_fail = 10;
        Pipeline pipeline(options);
        check(pipeline.run() == 1 && detector.calls == 10 && pipeline.processedFrames() == 0,
            "failure: stops with exit code 1 at the limit");
    }
    {
        FakeDetector detector([](int) { return true; });
        PipelineOptions options = noDisplay(path);
        options.detector = &detector;
        Pipeline pipeline(options);
        check(pipeline.run() == 1 && detector.calls == 30, "failure: default limit is 30 frames");
    }
}

// 화면 안에 머리가 보이는 맨머리 작업자를 계속 탐지하는 가짜 탐지기
class BareHeadDetector : public FakeDetector {
public:
    BareHeadDetector() : FakeDetector([](int) { return false; }) {}

    std::vector<Detection> detect(const cv::Mat&, const LetterboxInfo&) override
    {
        return { Detection{ 0, 0.9f, cv::Rect2f(60.0f, 15.0f, 40.0f, 100.0f) } };
    }
};

void testJudge(const std::string& path)
{
    BareHeadDetector detector;
    PipelineOptions options = noDisplay(path);
    options.detector = &detector;
    options.judge.persist_sec = 1.0;  // 테스트 영상이 3초라서 줄임
    options.judge.missing_helmet_as_violation = true;
    Pipeline pipeline(options);
    check(pipeline.run() == 0 && pipeline.alerts().size() == 1 && pipeline.alerts()[0].item == "helmet",
        "judge: bare head makes one helmet alert");
    check(pipeline.run() == 0 && pipeline.alerts().size() == 1, "judge: second run starts again");

    options.judge.missing_helmet_as_violation = JudgeOptions().missing_helmet_as_violation;
    Pipeline off(options);
    check(off.run() == 0 && off.alerts().empty(), "judge: the missing helmet rule is off by default");

    options.judge.min_valid = 99;
    Pipeline bad(options);
    check(bad.run() == 4 && bad.processedFrames() == 0, "judge: invalid options exit with 4");
}

// ALM-01~04 연결: 경고 하나에 캡처 한 장과 CSV 한 줄이 생기는지 확인함
void testAlert(const std::string& path)
{
    const auto csv = alertDir() / "events.csv";
    const auto captures = alertDir() / "captures";

    BareHeadDetector detector;
    PipelineOptions options = noDisplay(path);
    options.detector = &detector;
    options.judge.persist_sec = 1.0;
    options.judge.missing_helmet_as_violation = true;

    std::error_code ec;
    std::filesystem::remove_all(alertDir(), ec);
    Pipeline pipeline(options);
    check(pipeline.run() == 0 && pipeline.alerts().size() == 1, "alert: one alert is accepted");
    check(countLines(csv) == 2, "alert: CSV has a header and one row");
    check(countFiles(captures) == 1, "alert: one capture is saved without a window");

    // 다시 실행하면 경고 상태는 처음부터 시작하고, CSV는 헤더 없이 뒤에 이어 씀 (ALM-03)
    check(pipeline.run() == 0 && countLines(csv) == 3, "alert: second run appends one row");

    std::filesystem::remove_all(alertDir(), ec);
    options.judge.missing_helmet_as_violation = false;
    Pipeline quiet(options);
    check(quiet.run() == 0 && !std::filesystem::exists(csv), "alert: no alert writes no CSV");

    options.alert.jpeg_quality = 101;
    Pipeline bad(options);
    check(bad.run() == 4 && bad.processedFrames() == 0, "alert: invalid options exit with 4");

    std::filesystem::remove_all(alertDir(), ec);
}

int play(const std::string& path, bool display)
{
    PipelineOptions options;
    options.input = path;
    options.display = display;

    Pipeline pipeline(options);
    return pipeline.run();
}

std::unique_ptr<IDetector> makeDetector(const std::string& engine)
{
    if (engine == "opencv") return std::make_unique<OpenCvDnnDetector>();
#ifdef PPE_WITH_ORT
    if (engine == "ort-cpu") return std::make_unique<OrtDetector>(OrtDevice::Cpu);
    if (engine == "ort-cuda") return std::make_unique<OrtDetector>(OrtDevice::Cuda);
#endif
    return nullptr;
}

// 명세의 시작 순서: 모델 로드 -> 영상 열기 -> 창 생성
int runDetect(int argc, char** argv)
{
    const auto detector = makeDetector(argv[2]);
    if (!detector) {
        std::cerr << "[ERROR] Unknown or unavailable engine: " << argv[2] << "\n";
        return 3;
    }

    ModelMeta meta;
    std::string error;
    if (!ModelMeta::load(argv[5], meta, error) || !detector->load(argv[3], argv[4], meta, error)) {
        std::cerr << "[ERROR] " << error << "\n";
        return 3;
    }

    PipelineOptions options;
    options.input = argv[6];
    options.model_size = meta.imgsz;
    options.pad_value = meta.pad_value;
    options.scale = meta.scale;
    options.swap_rb = meta.swap_rb;
    options.detector = detector.get();
    for (int i = 7; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--debug-draw") options.debug_draw = true;
        if (flag == "--no-display") options.display = false;
        if (flag == "--judge-log" && i + 1 < argc) options.judge_log = argv[++i];
        if (flag == "--missing-helmet") options.judge.missing_helmet_as_violation = true;
        if (flag == "--track-log" && i + 1 < argc) options.track_log = argv[++i];
    }

    Pipeline pipeline(options);
    return pipeline.run();
}

}  // namespace 끝

int main(int argc, char** argv)
{
    if (argc >= 3 && std::string(argv[1]) == "--play") {
        const bool no_display = argc >= 4 && std::string(argv[3]) == "--no-display";
        return play(argv[2], !no_display);
    }
    if (argc >= 7 && std::string(argv[1]) == "--detect") {
        return runDetect(argc, argv);
    }

    const auto dir = std::filesystem::temp_directory_path();
    const std::string path = (dir / "ppe_test_pipeline.avi").string();
    if (!writeVideo(path)) {
        std::cerr << "[ERROR] Cannot create the test video: " << path << "\n";
        return 1;
    }

    testBadPath();
    testRun(path);
    testDetector(path);
    testJudge(path);
    testAlert(path);

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove_all(alertDir(), ec);

    std::cout << (g_failed == 0 ? "\nALL PASSED\n" : "\nFAILED: " + std::to_string(g_failed) + "\n");
    return g_failed == 0 ? 0 : 1;
}
