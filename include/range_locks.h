#pragma once
#include <cstdint>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

namespace GTSim {
// Active atomic intervals are disjoint. The first successor and its predecessor
// therefore suffice to detect an overlap; different allocations never conflict.
class RangeLocks {
    using Key = std::pair<int, std::uint64_t>;
    std::map<Key, std::uint64_t> ranges;
public:
    bool overlaps(int allocation, std::uint64_t begin, std::uint64_t end) const {
        auto next = ranges.lower_bound({allocation, begin});
        if (next != ranges.end() && next->first.first == allocation && next->first.second < end)
            return true;
        if (next == ranges.begin()) return false;
        auto previous = std::prev(next);
        return previous->first.first == allocation && previous->second > begin;
    }
    void acquire(int allocation, std::uint64_t begin, std::uint64_t end) {
        if (begin >= end || overlaps(allocation, begin, end))
            throw std::logic_error("invalid or overlapping atomic lock");
        ranges.emplace(Key{allocation, begin}, end);
    }
    void release(int allocation, std::uint64_t begin) {
        if (!ranges.erase({allocation, begin})) throw std::logic_error("missing atomic lock");
    }
};
} // namespace GTSim
