#include "judge/WearJudge.h"

#include "judge/Regions.h"

#include <algorithm>
#include <cmath>

namespace {

// classes.txt 순서 (변경 금지)
const int kHelmet = 1;
const int kVest = 2;
const int kNoHelmet = 3;
const int kNoVest = 4;

// 한 사람에게 배정된 장비 박스의 최고 점수. 없으면 음수
struct Evidence {
    float wearing = -1.0f;
    float not_wearing = -1.0f;
    bool contested = false;  // 조건은 맞았지만 다른 사람에게 배정된 박스가 있음

    bool empty() const { return wearing < 0.0f && not_wearing < 0.0f; }
    Wear result() const
    {
        if (empty()) return Wear::UNKNOWN;
        return wearing >= not_wearing ? Wear::WEARING : Wear::NOT_WEARING;
    }
};

cv::Point2f centerOf(const cv::Rect2f& r) { return { r.x + r.width / 2.0f, r.y + r.height / 2.0f }; }

float distance(const cv::Point2f& a, const cv::Point2f& b) { return std::hypot(a.x - b.x, a.y - b.y); }

// 조건에 맞는 사람과 포함 비율, 예상 위치까지의 거리(사람 높이로 나눔)
struct Candidate {
    size_t person;
    float overlap;
    float dist;
};

}  // namespace 끝

std::vector<WearResult> WearJudge::judge(const std::vector<TrackState>& tracks,
    const std::vector<Detection>& detections, const cv::Size& frame) const
{
    // 이번 프레임에 탐지된 사람만 봄
    // TENTATIVE는 결과를 내지 않지만 자기 장비를 가져가야 하므로 배정에는 넣음
    std::vector<TrackState> people;
    for (const TrackState& t : tracks) {
        if (t.state != TrackState::LOST && t.box.height > 0.0f && t.box.width > 0.0f) people.push_back(t);
    }

    std::vector<Evidence> helmets(people.size()), vests(people.size());
    for (const Detection& d : detections) {
        const bool is_head = d.class_id == kHelmet || d.class_id == kNoHelmet;
        const bool is_torso = d.class_id == kVest || d.class_id == kNoVest;
        if (!is_head && !is_torso) continue;

        std::vector<Candidate> candidates;
        const cv::Point2f center = centerOf(d.box);
        for (size_t i = 0; i < people.size(); ++i) {
            const cv::Rect2f& person = people[i].box;
            // 머리 박스는 사람 박스 위로 튀어나올 수 있으므로 머리 영역까지 합친 범위로 잼
            const cv::Rect2f head = headRegion(person, options_);
            const cv::Rect2f range = is_head ? (person | head) : person;
            const cv::Rect2f& allowed = is_head ? head : person;
            const float overlap = coveredRatio(d.box, range);
            if (overlap < options_.assign_overlap || !allowed.contains(center)) continue;
            const cv::Point2f expected = is_head ? centerOf(head) : torsoCenter(person);
            candidates.push_back({ i, overlap, distance(center, expected) / person.height });
        }
        if (candidates.empty()) continue;

        float best_overlap = 0.0f;
        for (const Candidate& c : candidates) best_overlap = std::max(best_overlap, c.overlap);
        const Candidate* owner = nullptr;
        for (const Candidate& c : candidates) {
            if (c.overlap < best_overlap - options_.assign_tie) continue;
            if (owner == nullptr || c.dist < owner->dist) owner = &c;
        }

        std::vector<Evidence>& items = is_head ? helmets : vests;
        for (const Candidate& c : candidates) {
            if (&c != owner) items[c.person].contested = true;
        }
        Evidence& e = items[owner->person];
        float& score = (d.class_id == kHelmet || d.class_id == kVest) ? e.wearing : e.not_wearing;
        score = std::max(score, d.score);
    }

    const cv::Rect2f screen(0.0f, 0.0f, static_cast<float>(frame.width), static_cast<float>(frame.height));
    std::vector<WearResult> results;
    for (size_t i = 0; i < people.size(); ++i) {
        const TrackState& t = people[i];
        if (t.state != TrackState::CONFIRMED) continue;

        WearResult result;
        result.track_id = t.id;
        const bool usable = t.box.height >= options_.min_person_h
            && 1.0f - coveredRatio(t.box, screen) <= options_.max_out_ratio;
        if (usable) {
            result.helmet = helmets[i].result();
            result.vest = vests[i].result();

            // 머리가 보이는데 helmet도 no-helmet도 없으면 미착용
            // 겹친 사람에게 배정된 머리 박스가 있으면 누구 것인지 확실하지 않으므로 UNKNOWN으로 둠
            if (options_.missing_helmet_as_violation && helmets[i].empty() && !helmets[i].contested) {
                std::vector<cv::Rect2f> others;
                for (size_t j = 0; j < people.size(); ++j) {
                    if (j != i) others.push_back(people[j].box);
                }
                if (headVisible(t.box, others, frame, options_)) result.helmet = Wear::NOT_WEARING;
            }
        }
        results.push_back(result);
    }
    return results;
}
