#include "judge/Accumulator.h"

#include <algorithm>

void Accumulator::push(Wear result)
{
    recent_.push_back(result);
    while (static_cast<int>(recent_.size()) > window_) recent_.pop_front();
}

std::optional<double> Accumulator::notWearingRatio() const
{
    const auto missing = std::count(recent_.begin(), recent_.end(), Wear::NOT_WEARING);
    const auto wearing = std::count(recent_.begin(), recent_.end(), Wear::WEARING);
    const auto valid = missing + wearing;
    if (valid <= 0 || valid < min_valid_) return std::nullopt;
    return static_cast<double>(missing) / static_cast<double>(valid);
}
