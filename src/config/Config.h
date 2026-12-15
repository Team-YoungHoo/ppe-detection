// SYS-03 설정값 관리
//
// configs/default.yaml을 cv::FileStorage로 읽어 각 모듈의 Options 구조체를 채움
//   input.*    -> PipelineOptions.input
//   model.*    -> ModelConfig (모델 파일 경로, 추론 엔진)
//   detect.*   -> DetectConfig (클래스별 신뢰도 임계값, NMS IoU). 모델을 불러온 뒤 IDetector에 넘김
//   pipeline.* -> PipelineOptions (max_consecutive_fail)
//   track.*    -> TrackerOptions
//   judge.*    -> JudgeOptions
//   alert.*    -> AlertOptions
//   ui.*       -> RenderOptions (BGR 색은 [b, g, r])
// Python이 쓰는 train:, eval:, compare: 섹션은 경고 없이 건너뜀 (같은 파일을 공유함)
//
// 필수 키: input.path, model.onnx, model.classes, model.meta, model.engine
// 나머지 키가 없으면 코드 기본값을 씀. C++ 섹션 안의 알 수 없는 키는 경고 후 무시함

#pragma once

#include "detect/Detector.h"
#include "pipeline/Pipeline.h"

#include <string>
#include <vector>

struct ModelConfig {
    std::string onnx;     // model.onnx    (best.onnx 경로)
    std::string classes;  // model.classes (classes.txt 경로)
    std::string meta;     // model.meta    (model.yaml 경로)
    std::string engine = "opencv";  // model.engine: opencv, ort-cpu, ort-cuda
};

// DET-03, DET-04. 기본값은 Detector.h의 시작용 값과 같음 (최종값은 검증 영상 실험으로 정함)
struct DetectConfig {
    float conf_person = kDefaultConfThreshold;     // detect.conf_person
    float conf_helmet = kDefaultConfThreshold;     // detect.conf_helmet
    float conf_vest = kDefaultConfThreshold;       // detect.conf_vest
    float conf_no_helmet = kDefaultConfThreshold;  // detect.conf_no_helmet
    float conf_no_vest = kDefaultConfThreshold;    // detect.conf_no_vest
    float nms_iou = kDefaultNmsIou;                // detect.nms_iou

    // IDetector::setConfThresholds()에 넘길 순서 (= classes.txt 순서: person, helmet, vest, no-helmet, no-vest)
    std::vector<float> confThresholds() const
    {
        return { conf_person, conf_helmet, conf_vest, conf_no_helmet, conf_no_vest };
    }
};

struct AppConfig {
    ModelConfig model;
    DetectConfig detect;
    PipelineOptions pipeline;  // input, max_consecutive_fail, track, judge, alert, render
};

namespace Config {

// 설정 파일을 읽어 out을 채움. 실패하면 false와 이유를 반환하고 호출한 쪽에서 종료 코드 4로 끝냄
// warnings에는 무시한 키를 담음 (실패해도 out은 바꾸지 않음)
bool load(const std::string& path, AppConfig& out, std::string& error, std::vector<std::string>& warnings);

// 값 범위와 값끼리 맞는지 검사함 (judge·alert는 각 모듈의 validate()를 씀)
bool validate(const AppConfig& config, std::string& error);

// CLI 옵션으로 설정값 하나를 덮어씀 (SYS-04). 예: key "judge.enter_ratio", value "0.8"
// 색은 "b,g,r", 참·거짓은 true/false. 알 수 없는 키나 형식이 틀린 값이면 false
// 덮어쓴 뒤에는 validate()로 다시 검사해야 함
bool applyOverride(AppConfig& config, const std::string& key, const std::string& value, std::string& error);

// 최종 설정값을 "키 = 값" 한 줄씩 반환함 (실험 재현용으로 시작할 때 로그에 출력)
std::vector<std::string> describe(const AppConfig& config);

}  // namespace Config
