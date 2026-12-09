// JDG-01~06 착용 판단 설정값
//
// configs/default.yaml의 judge: 섹션과 같은 기본값 (Config 로더 SYS-03이 yaml 값으로 덮어씀)
// 모두 시작값이며 검증 영상 실험으로 조정함

#pragma once

#include <string>

struct JudgeOptions {
    // JDG-01 머리 영역 (사람 박스 윗부분, 값은 사람 박스 높이에 대한 비율)
    // v3 train·valid 라벨의 안전모 중심 위치로 정함 (서 있는 사람의 99%가 0.24 이내)
    float head_ratio = 0.25f;       // 서 있는 사람 (가로/세로 < wide_aspect)
    float head_ratio_wide = 0.40f;  // 몸을 숙였거나 상반신만 보이는 사람
    float head_up_margin = 0.10f;   // 안전모가 사람 박스 위로 튀어나오는 만큼의 여유
    float wide_aspect = 0.8f;
    float lying_aspect = 1.2f;      // 이보다 넓으면 머리 위치를 믿을 수 없음

    // JDG-03, 04 프레임 단위 판단
    float assign_overlap = 0.5f;    // 장비 박스가 사람에게 속하는 최소 포함 비율
    float assign_tie = 0.05f;       // 포함 비율 차이가 이 이하면 동점. 예상 위치와 가까운 사람에게 배정
    float min_person_h = 80.0f;     // px. 이보다 작은 사람은 판단하지 않음
    float max_out_ratio = 0.2f;     // 사람 박스·머리 영역이 화면 밖으로 이보다 많이 나가면 UNKNOWN
    float edge_ratio = 0.02f;       // 사람 박스 위쪽이 화면 위 끝에서 (높이 x 이 값) 이내면 머리가 잘린 것으로 봄
    float occlusion_ratio = 0.3f;   // 머리 영역이 앞사람에게 이보다 많이 가려지면 안 보이는 것으로 봄
    // 머리가 보이는데 안전모가 없으면 미착용으로 봄
    // 2026-12-01 영상 2개에서 맞는 경고는 늘지 않고 오경보만 4건 늘어 기본값을 끔 (숙인 자세 3, 사람 오탐 1)
    bool missing_helmet_as_violation = false;

    // JDG-05 다중 프레임 누적
    int window_frames = 15;
    int min_valid = 8;

    // JDG-06 상태 머신
    double enter_ratio = 0.7;
    double exit_ratio = 0.3;
    double persist_sec = 3.0;
    double recover_sec = 1.0;

    // 값이 서로 맞는지 검사함. 잘못된 값이면 false와 이유를 반환하고 호출한 쪽에서 종료 코드 4로 끝냄
    bool validate(std::string& error) const;
};
