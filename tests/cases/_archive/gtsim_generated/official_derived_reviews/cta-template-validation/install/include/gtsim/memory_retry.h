#pragma once
#include "memory.h"
#include <cstdint>
#include <map>
#include <queue>
#include <tuple>

namespace GTSim {
class NoC;

// Prepared after placement, at the first memory issue. A resident CTA never
// migrates, and its nodes outlive all requests. No retry needs a node hash lookup
// or another walk through entry_for(). Direction/ranges are immutable as well.
struct MemoryRequest {
    DAGNode* node = nullptr;
    Memory* port = nullptr;
    L2Cache* cache = nullptr;
    NoC* noc = nullptr;
    int destination = -1;
    int bytes = 0, bank_conflict = 0, service_penalty = 0, ready_cycle = 0;
    bool write = false;
    std::optional<GlobalMemoryRequest> source;

    auto admission_group() const {
        // Cache read/write ingress is shared, but atomic slots constrain only
        // atomics. Memory ports have separate read/write queue capacities.
        const void* resource = cache ? static_cast<const void*>(cache) :
                               port ? static_cast<const void*>(port) : static_cast<const void*>(noc);
        return std::make_tuple(cache ? 0 : port ? 1 : 2,
            reinterpret_cast<std::uintptr_t>(resource), cache ? node->atomic_add : port ? write : false);
    }
};

struct RetryStatistics {
    std::uint64_t eligible = 0, attempted = 0, accepted = 0, capacity_skipped = 0;
    std::uint64_t issue_limit_skipped = 0, peak_pending = 0;
};

class MemoryRetryQueue {
    using Sequence = std::uint64_t;
    using Ready = std::map<Sequence, MemoryRequest>;
    struct Group {
        Ready ready;
        std::multimap<int, std::pair<Sequence, MemoryRequest>> delayed;
        Ready::iterator cursor;
        std::size_t unvisited = 0;
    };
    using Key = decltype(MemoryRequest{}.admission_group());
    std::map<Key, Group> groups;
    Sequence next_sequence = 0;
    std::size_t pending = 0;

public:
    RetryStatistics statistics;
    bool empty() const { return pending == 0; }
    std::size_t size() const { return pending; }

    void push(MemoryRequest request) {
        auto& group = groups[request.admission_group()];
        auto cycle = request.ready_cycle;
        group.delayed.emplace(cycle, std::make_pair(next_sequence++, std::move(request)));
        statistics.peak_pending = std::max(statistics.peak_pending, std::uint64_t(++pending));
    }

    template<class Attempt>
    void drain(int cycle, bool grouped, Attempt&& attempt) {
        if (empty()) return;
        struct Candidate {
            Sequence sequence;
            Group* group;
            bool operator<(const Candidate& other) const { return sequence > other.sequence; }
        };
        std::priority_queue<Candidate> candidates;
        for (auto& [key, group] : groups) {
            while (!group.delayed.empty() && group.delayed.begin()->first <= cycle) {
                auto it = group.delayed.begin();
                group.ready.emplace(it->second.first, std::move(it->second.second));
                group.delayed.erase(it);
            }
            group.cursor = group.ready.begin();
            group.unvisited = group.ready.size();
            statistics.eligible += group.unvisited;
            if (group.unvisited) candidates.push({group.cursor->first, &group});
        }
        while (!candidates.empty()) {
            auto* group = candidates.top().group;
            candidates.pop();
            auto current = group->cursor++;
            --group->unvisited;
            ++statistics.attempted;
            auto result = attempt(current->second);
            if (result == Admission::Accepted) {
                group->ready.erase(current);
                --pending;
                ++statistics.accepted;
            }
            if (grouped && result == Admission::IssueLimit) {
                // This queue contains only cache requests on the same SP.
                // Its cycle issue budget cannot recover before the next step.
                statistics.issue_limit_skipped += group->unvisited;
                while (!candidates.empty()) {
                    statistics.issue_limit_skipped += candidates.top().group->unvisited;
                    candidates.pop();
                }
                break;
            }
            if (grouped && capacity_blocked(result)) {
                statistics.capacity_skipped += group->unvisited;
                continue;
            }
            // An address conflict only parks this request. Other addresses,
            // including later requests to the same cache, retain their turn.
            if (group->unvisited) candidates.push({group->cursor->first, group});
        }
        for (auto it = groups.begin(); it != groups.end();) {
            if (it->second.ready.empty() && it->second.delayed.empty()) it = groups.erase(it);
            else ++it;
        }
    }
};
} // namespace GTSim
