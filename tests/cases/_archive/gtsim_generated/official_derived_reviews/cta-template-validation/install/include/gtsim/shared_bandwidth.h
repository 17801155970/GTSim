#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace GTSim {

// Fluid byte service over [cycle, cycle+1). Each active endpoint has one vote,
// independent of request count. Directions share that vote equally while ready.
// Partial service belongs to the request, never to an idle endpoint's credit.
class SharedBandwidth {
public:
    struct Stats {
        double read_bytes = 0, write_bytes = 0;
        unsigned long long active_cycles = 0, wait_cycles = 0, blocked_cycles = 0;
    };
    struct Sample {
        int cycle, endpoint;
        double read_demand, write_demand, read_bytes, write_bytes;
        bool blocked;
    };
    using Ready = std::function<bool(int)>;
    using Complete = std::function<void(int)>;
    SharedBandwidth(int endpoints, int total, int read_cap, int write_cap,
                    int global_write_cap, int latency)
        : total(total), read_cap(read_cap), write_cap(write_cap),
          global_write_cap(global_write_cap), latency(latency), queues(endpoints), stats(endpoints) {
        if (endpoints <= 0 || total <= 0 || read_cap < 0 || write_cap < 0 || global_write_cap <= 0 || latency < 0)
            throw std::invalid_argument("invalid shared bandwidth configuration");
    }
    void enqueue(int endpoint, bool write, int bytes, Ready ready, Complete complete) {
        if (endpoint < 0 || endpoint >= static_cast<int>(queues.size()) || bytes <= 0)
            throw std::invalid_argument("invalid shared bandwidth endpoint or byte count");
        queues[endpoint][write].push_back({double(bytes), std::move(ready), std::move(complete)});
    }
    bool busy() const {
        if (!deliveries.empty()) return true;
        for (const auto& endpoint : queues)
            for (const auto& queue : endpoint) if (!queue.empty()) return true;
        return false;
    }
    void step(int cycle) {
        // Deliver separately: a callback may enqueue new work on this resource.
        auto end = deliveries.upper_bound(cycle);
        std::vector<Complete> callbacks;
        for (auto it = deliveries.begin(); it != end; ++it) callbacks.push_back(std::move(it->second));
        deliveries.erase(deliveries.begin(), end);
        for (auto& callback : callbacks) callback(cycle);

        const size_t count = queues.size();
        std::vector<std::array<double,2>> demand(count), grant(count), queued(count);
        std::vector<bool> blocked(count, false);
        for (size_t e = 0; e < count; ++e) {
            for (int d = 0; d < 2; ++d) {
                // Oldest-ready per endpoint/direction. Background writebacks can
                // bypass a write waiting for the capacity those writebacks release.
                for (auto& job : queues[e][d]) {
                    job.eligible = !job.ready || job.ready(cycle);
                    if (!job.eligible) { blocked[e] = true; continue; }
                    demand[e][d] += job.remaining;
                }
                queued[e][d] = demand[e][d];
                const int cap = d ? write_cap : read_cap;
                if (cap) demand[e][d] = std::min(demand[e][d], double(cap));
            }
        }
        auto left = demand;
        double available = total, writes = global_write_cap;
        // Progressive filling. A CE gets one weight, divided between its ready
        // directions. On any cap/demand boundary recompute the active set.
        while (available > epsilon) {
            std::vector<std::array<double,2>> weight(count);
            double active = 0, write_weight = 0, delta = std::numeric_limits<double>::max();
            for (size_t e = 0; e < count; ++e) {
                bool r = left[e][0] > epsilon, w = left[e][1] > epsilon && writes > epsilon;
                int dirs = int(r) + int(w);
                if (!dirs) continue;
                ++active;
                for (int d = 0; d < 2; ++d) if (d ? w : r) {
                    weight[e][d] = 1.0 / dirs;
                    delta = std::min(delta, left[e][d] / weight[e][d]);
                }
                write_weight += weight[e][1];
            }
            if (!active) break;
            delta = std::min(delta, available / active);
            if (write_weight) delta = std::min(delta, writes / write_weight);
            for (size_t e = 0; e < count; ++e) for (int d = 0; d < 2; ++d) {
                double bytes = delta * weight[e][d];
                grant[e][d] += bytes; left[e][d] -= bytes;
                available -= bytes;
                if (d) writes -= bytes;
            }
        }
        for (size_t e = 0; e < count; ++e) {
            auto& s = stats[e];
            s.read_bytes += grant[e][0]; s.write_bytes += grant[e][1];
            if (demand[e][0] + demand[e][1] > epsilon) ++s.active_cycles;
            if (queued[e][0] + queued[e][1] > grant[e][0] + grant[e][1] + epsilon) ++s.wait_cycles;
            if (blocked[e]) ++s.blocked_cycles;
            if (trace_enabled && (demand[e][0] + demand[e][1] > epsilon || blocked[e]))
                trace.push_back({cycle, int(e), demand[e][0], demand[e][1], grant[e][0], grant[e][1], blocked[e]});
            for (int d = 0; d < 2; ++d) {
                auto& queue = queues[e][d];
                double bytes = grant[e][d];
                for (auto it = queue.begin(); bytes > epsilon && it != queue.end();) {
                    auto& job = *it;
                    if (!job.eligible) { ++it; continue; }
                    double part = std::min(bytes, job.remaining);
                    job.remaining -= part; bytes -= part;
                    if (job.remaining <= epsilon) {
                        deliveries.emplace(cycle + 1 + latency, std::move(job.complete));
                        it = queue.erase(it);
                    } else ++it;
                }
            }
        }
    }
    int total, read_cap, write_cap, global_write_cap, latency;
    bool trace_enabled = false;
private:
    static constexpr double epsilon = 1e-8;
    struct Job { double remaining; Ready ready; Complete complete; bool eligible = false; };
    std::vector<std::array<std::deque<Job>,2>> queues;
    std::multimap<int, Complete> deliveries;
public:
    std::vector<Stats> stats;
    std::vector<Sample> trace;
};
} // namespace GTSim
