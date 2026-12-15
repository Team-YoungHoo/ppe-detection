// SYS-04 실행 프로그램 (safety_app)
//
// 순서: 실행 옵션 읽기 -> 설정 파일 읽기(SYS-03) -> 모델 로드(DET-01) -> 파이프라인 실행(SYS-05)
//
// 사용법: safety_app --input <영상 파일 또는 카메라 번호> [옵션]  (전체 옵션은 printUsage 참고)
// 종료 코드 (기능 명세 2-4): 0 정상, 1 알 수 없는 오류, 2 입력 영상 오류, 3 모델 오류, 4 설정 오류

#include "common/Log.h"
#include "config/Config.h"
#include "config/ModelMeta.h"
#include "detect/IDetector.h"
#include "detect/OpenCvDnnDetector.h"
#include "pipeline/Pipeline.h"
#ifdef PPE_WITH_ORT
#include "detect/OrtDetector.h"
#endif

#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

const int kExitOk = 0;
const int kExitUnknownError = 1;
const int kExitInputError = 2;
const int kExitModelError = 3;
const int kExitConfigError = 4;

const char* const kDefaultConfig = "configs/default.yaml";

void printUsage(std::ostream& out)
{
    out << "Usage: safety_app --input <video file | camera index> [options]\n"
        << "\n"
        << "Options:\n"
        << "  --input <path|N>      video file path or camera index (required, e.g. 0)\n"
        << "  --config <yaml>       config file (default: " << kDefaultConfig << ")\n"
        << "  --model <onnx>        ONNX model file (overrides model.onnx)\n"
        << "  --output <dir>        folder for alert captures and events.csv (default: output)\n"
        << "  --no-display          run without the monitor window\n"
        << "  --debug-draw          draw raw detections and FPS\n"
        << "  --benchmark           measure processing speed (EVL-02, not implemented yet)\n"
        << "  --track-log <csv>     save tracks of every frame\n"
        << "  --judge-log <csv>     save wear judgement of every frame\n"
        << "  --set <key>=<value>   override one config value, e.g. --set judge.enter_ratio=0.8\n"
        << "  --help                show this message\n"
        << "\n"
        << "Exit codes: 0 ok, 1 unknown error, 2 input video error, 3 model error, 4 config error\n";
}

// 명령줄 옵션
struct CliOptions {
    std::string input;
    std::string config = kDefaultConfig;
    std::string model;
    std::string output;
    bool no_display = false;
    bool debug_draw = false;
    bool benchmark = false;
    bool help = false;
    std::string track_log;
    std::string judge_log;
    std::vector<std::pair<std::string, std::string>> overrides;  // --set key=value
};

// 옵션 형식이 틀리면 false와 이유를 반환함
bool parseArgs(int argc, char** argv, CliOptions& cli, std::string& error)
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // 값이 필요한 옵션은 다음 인자를 값으로 씀
        auto value = [&](std::string& out) {
            if (i + 1 >= argc) {
                error = "missing value for " + arg;
                return false;
            }
            out = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") cli.help = true;
        else if (arg == "--no-display") cli.no_display = true;
        else if (arg == "--debug-draw") cli.debug_draw = true;
        else if (arg == "--benchmark") cli.benchmark = true;
        else if (arg == "--input") { if (!value(cli.input)) return false; }
        else if (arg == "--config") { if (!value(cli.config)) return false; }
        else if (arg == "--model") { if (!value(cli.model)) return false; }
        else if (arg == "--output") { if (!value(cli.output)) return false; }
        else if (arg == "--track-log") { if (!value(cli.track_log)) return false; }
        else if (arg == "--judge-log") { if (!value(cli.judge_log)) return false; }
        else if (arg == "--set") {
            std::string pair;
            if (!value(pair)) return false;
            const auto eq = pair.find('=');
            if (eq == std::string::npos || eq == 0) {
                error = "--set needs <key>=<value>: " + pair;
                return false;
            }
            cli.overrides.emplace_back(pair.substr(0, eq), pair.substr(eq + 1));
        } else {
            error = "unknown option: " + arg;
            return false;
        }
    }
    return true;
}

// 설정 파일 값에 명령줄 값을 덮어씀 (명령줄이 우선)
bool applyCli(const CliOptions& cli, AppConfig& config, std::string& error)
{
    std::vector<std::pair<std::string, std::string>> values;
    values.emplace_back("input.path", cli.input);
    if (!cli.model.empty()) values.emplace_back("model.onnx", cli.model);
    if (!cli.output.empty()) {
        const std::filesystem::path dir = std::filesystem::u8path(cli.output);
        values.emplace_back("alert.capture_dir", (dir / "captures").u8string());
        values.emplace_back("alert.csv_path", (dir / "events.csv").u8string());
    }
    values.insert(values.end(), cli.overrides.begin(), cli.overrides.end());

    for (const auto& [key, value] : values) {
        if (!Config::applyOverride(config, key, value, error)) return false;
    }
    return Config::validate(config, error);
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

int run(int argc, char** argv)
{
    // 1. 실행 옵션
    CliOptions cli;
    std::string error;
    if (!parseArgs(argc, argv, cli, error)) {
        Log::error() << error;
        printUsage(std::cerr);
        return kExitConfigError;
    }
    if (cli.help) {
        printUsage(std::cout);
        return kExitOk;
    }
    if (cli.input.empty()) {
        Log::error() << "--input is required";
        printUsage(std::cerr);
        return kExitInputError;
    }

    // 2. 설정 파일 (SYS-03). 명령줄 값이 설정 파일 값보다 우선함
    AppConfig config;
    std::vector<std::string> warnings;
    if (!Config::load(cli.config, config, error, warnings)) {
        Log::error() << error;
        return kExitConfigError;
    }
    for (const std::string& w : warnings) Log::warn() << w;
    if (!applyCli(cli, config, error)) {
        Log::error() << error;
        return kExitConfigError;
    }
    // 실험 재현용으로 최종 설정값을 한 번 남김
    Log::info() << "Config: " << cli.config;
    for (const std::string& line : Config::describe(config)) Log::info() << "  " << line;
    if (cli.benchmark) Log::warn() << "--benchmark is not implemented yet (EVL-02), running normally";

    // 3. 모델 로드 (DET-01, DET-05, DET-07)
    const auto detector = makeDetector(config.model.engine);
    if (!detector) {
        Log::error() << "Engine not available in this build: " << config.model.engine
                     << " (build with ONNXRUNTIME_ROOT for ort-*)";
        return kExitModelError;
    }
    ModelMeta meta;
    if (!ModelMeta::load(config.model.meta, meta, error)
        || !detector->load(config.model.onnx, config.model.classes, meta, error)) {
        Log::error() << error;
        return kExitModelError;
    }
    // 탐지 임계값 (DET-03, DET-04). 값 범위는 설정을 읽을 때 검사했고, 여기서는 모델의 클래스 수와 맞는지 확인함
    if (!detector->setConfThresholds(config.detect.confThresholds(), error)
        || !detector->setNmsIou(config.detect.nms_iou, error)) {
        Log::error() << error << " (detect.* in " << cli.config << ")";
        return kExitConfigError;
    }

    // 4. 파이프라인 실행 (SYS-05). 영상을 열지 못하면 2, 설정 오류면 4를 반환함
    PipelineOptions options = config.pipeline;
    options.model_size = meta.imgsz;
    options.pad_value = meta.pad_value;
    options.scale = meta.scale;
    options.swap_rb = meta.swap_rb;
    options.display = !cli.no_display;
    options.debug_draw = cli.debug_draw;
    options.track_log = cli.track_log;
    options.judge_log = cli.judge_log;
    options.detector = detector.get();

    Pipeline pipeline(options);
    return pipeline.run();
}

}  // namespace 끝

int main(int argc, char** argv)
{
    // 처리 중 예상하지 못한 예외는 여기서 잡아 종료 코드 1로 끝냄
    // 예외가 여기까지 오는 동안 Pipeline 안의 EventLogger가 소멸하면서 남은 경고 기록을 저장함
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        Log::error() << "Unexpected error: " << e.what();
    } catch (...) {
        Log::error() << "Unexpected error";
    }
    return kExitUnknownError;
}
