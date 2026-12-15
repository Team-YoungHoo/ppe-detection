# SYS-04 safety_app 종료 코드 테스트
#
# 사용법: cmake -DAPP=<safety_app 경로> -DSRC=<저장소 루트> -P tests/test_exit_codes.cmake
#         (ctest에서는 exit_codes로 자동 실행)
# 종료 코드 (기능 명세 2-4): 0 정상, 1 알 수 없는 오류, 2 입력 영상 오류, 3 모델 오류, 4 설정 오류
#
# 카메라·영상 없이 돌도록 영상을 열기 전에 끝나는 경우만 검사함
# 모델 파일(models/best.onnx, git 제외)이 있는 PC에서만 "없는 영상 -> 2"를 추가로 검사함

if(NOT APP OR NOT SRC)
  message(FATAL_ERROR "APP and SRC must be set")
endif()

# 저장소 루트에서 실행해 configs/default.yaml과 models/ 경로가 맞게 함
function(expect_exit name expected)
  execute_process(
    COMMAND "${APP}" ${ARGN}
    WORKING_DIRECTORY "${SRC}"
    RESULT_VARIABLE code
    OUTPUT_QUIET ERROR_QUIET)
  if(code STREQUAL "${expected}")
    message(STATUS "[PASS] ${name} -> ${code}")
  else()
    message(SEND_ERROR "[FAIL] ${name}: expected ${expected}, got ${code}")
  endif()
endfunction()

expect_exit("--help" 0 --help)
expect_exit("no --input" 2)
expect_exit("--input without value" 4 --input)
expect_exit("unknown option" 4 --input 0 --foo)
expect_exit("--set without '='" 4 --input 0 --set judge.enter_ratio)
expect_exit("config file not found" 4 --input 0 --config configs/none.yaml)
expect_exit("unknown config key" 4 --input 0 --set judge.foo=1)
expect_exit("value out of range" 4 --input 0 --set judge.enter_ratio=1.5)
expect_exit("unknown engine" 4 --input 0 --set model.engine=tensorrt)
expect_exit("confidence threshold out of range" 4 --input 0 --set detect.conf_no_helmet=1.5)
expect_exit("NMS IoU out of range" 4 --input 0 --set detect.nms_iou=-0.1)
expect_exit("model file not found" 3 --input 0 --no-display --model models/none.onnx)
expect_exit("model.yaml not found" 3 --input 0 --no-display --set model.meta=models/none.yaml)

if(EXISTS "${SRC}/models/best.onnx")
  expect_exit("video file not found" 2 --input none.mp4 --no-display)
else()
  message(STATUS "[SKIP] video file not found (models/best.onnx is not on this PC)")
endif()
