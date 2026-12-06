#include "judge/Regions.h"

#include <algorithm>
#include <cmath>

namespace {

// v3 라벨에서 조끼 중심의 중앙값 위치 (사람 박스 높이에 대한 비율)
const float kTorsoCenterRatio = 0.42f;

// 상체 영역의 위·아래 (사람 박스 높이에 대한 비율). v3 train의 vest·no-vest 박스로 정함
// 전신: 위 25% 지점 0.17, 아래 75% 지점 0.71 / 하반신이 안 보이는 사람: 0.23, 1.00
// Config 로더(SYS-03)가 준비되면 JudgeOptions로 옮김
const float kFullBodyAspect = 0.5f;  // 가로/세로가 이보다 작으면 전신이 보이는 것으로 봄
const float kTorsoTop = 0.15f;
const float kTorsoBottom = 0.70f;
const float kHalfTorsoTop = 0.22f;
const float kHalfTorsoBottom = 1.0f;

bool validBox(const cv::Rect2f& r)
{
    return std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.width) && std::isfinite(r.height)
        && r.width > 0.0f && r.height > 0.0f;
}

float bottomOf(const cv::Rect2f& r) { return r.y + r.height; }

float aspectOf(const cv::Rect2f& r) { return r.height > 0.0f ? r.width / r.height : 0.0f; }

}  // namespace 끝

cv::Rect2f headRegion(const cv::Rect2f& person, const JudgeOptions& options)
{
    if (!validBox(person)) return {};

    const float aspect = aspectOf(person);
    float ratio = options.head_ratio;
    if (aspect > options.lying_aspect) ratio = 1.0f;
    else if (aspect >= options.wide_aspect) ratio = options.head_ratio_wide;

    const float up = person.height * options.head_up_margin;
    return { person.x, person.y - up, person.width, person.height * ratio + up };
}

cv::Rect2f torsoRegion(const cv::Rect2f& person, const JudgeOptions& options)
{
    if (!validBox(person)) return {};

    const float aspect = aspectOf(person);
    if (aspect > options.lying_aspect) return person;

    const bool full_body = aspect < kFullBodyAspect;
    const float top = full_body ? kTorsoTop : kHalfTorsoTop;
    const float bottom = full_body ? kTorsoBottom : kHalfTorsoBottom;
    return { person.x, person.y + person.height * top, person.width, person.height * (bottom - top) };
}

cv::Point2f torsoCenter(const cv::Rect2f& person)
{
    return { person.x + person.width / 2.0f, person.y + person.height * kTorsoCenterRatio };
}

float coveredRatio(const cv::Rect2f& a, const cv::Rect2f& b)
{
    const float area = a.width * a.height;
    if (!(area > 0.0f) || !std::isfinite(area)) return 0.0f;
    const float w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    const float h = std::min(bottomOf(a), bottomOf(b)) - std::max(a.y, b.y);
    if (!(w > 0.0f) || !(h > 0.0f)) return 0.0f;
    return w * h / area;
}

bool headVisible(const cv::Rect2f& person, const std::vector<cv::Rect2f>& others,
    const cv::Size& frame, const JudgeOptions& options)
{
    // 누웠거나 깊이 숙인 사람은 박스 윗부분이 머리가 아닐 수 있음
    if (aspectOf(person) > options.lying_aspect) return false;

    // 탐지 박스는 화면 안으로 잘려 나오므로, 위쪽이 화면 끝에 붙어 있으면 머리가 잘린 것으로 봄
    if (person.y <= person.height * options.edge_ratio) return false;

    // 여유를 뺀 실제 머리 부분으로 검사함
    cv::Rect2f head = headRegion(person, options);
    head.height -= person.y - head.y;
    head.y = person.y;

    const cv::Rect2f screen(0.0f, 0.0f, static_cast<float>(frame.width), static_cast<float>(frame.height));
    if (1.0f - coveredRatio(head, screen) > options.max_out_ratio) return false;

    // 발이 더 아래에 있는 사람이 앞사람이라고 봄. 뒷사람은 머리를 가릴 수 없음
    return std::none_of(others.begin(), others.end(), [&](const cv::Rect2f& other) {
        return bottomOf(other) >= bottomOf(person) && coveredRatio(head, other) > options.occlusion_ratio;
    });
}
