#ifndef PIPELINE_H
#define PIPELINE_H

#include <string>
#include <stdexcept>
#include <vector>
#include <deque>
#include <algorithm>
#include <memory>
#include <tuple>
#include <utility>
#include <cstdint>
#include <limits>

namespace GTSim {

// A CU-wide pool can be reached by every scheduler. Ties use the lowest index.
class FUIssuePool {
    std::vector<int> next_issue;
public:
    explicit FUIssuePool(int count) : next_issue(count, 0) {}

    int available(int cycle) const {
        auto earliest = std::min_element(next_issue.begin(), next_issue.end());
        return *earliest <= cycle ? static_cast<int>(earliest - next_issue.begin()) : -1;
    }

    void reserve(int instance, int next_cycle) { next_issue.at(instance) = next_cycle; }
    bool multiple() const { return next_issue.size() > 1; }
};

// Pipeline for executing operations (Tensor, SIMD, SFU, LS)
class Pipeline {
public:
    std::string pipeline_name;
    int pipeline_latency;
    int pipeline_throughput;
    int pipeline_width;
    std::deque<std::tuple<int, int, int>> pipeline_executing_nodes;  // (node_id, subop_index, complete_cycle)
    std::shared_ptr<FUIssuePool> instances = std::make_shared<FUIssuePool>(1);
    int instance_base = 0; // CU-local ID of instance 0 for this pipeline
    bool work_rate = false;

    Pipeline(const std::string& name, int latency, int throughput, int width)
        : pipeline_name(name), pipeline_latency(latency),
          pipeline_throughput(throughput),
          pipeline_width(width) {}

    // Step function: returns list of completed (node_id, subop_index) pairs
    // Optimized: exploits FIFO property, only checks front of deque
    std::vector<std::pair<int, int>> step(int current_cycle) {
        std::vector<std::pair<int, int>> completed;

        // Pop completed nodes from front (FIFO order guaranteed by ordered insertion)
        while (!pipeline_executing_nodes.empty()) {
            const auto& [node_id, subop_index, complete_cycle] = pipeline_executing_nodes.front();

            if (current_cycle >= complete_cycle) {
                // Node completed, pop from front
                completed.push_back({node_id, subop_index});
                pipeline_executing_nodes.pop_front();
            } else {
                // Front node not ready, all subsequent nodes also not ready (FIFO)
                break;
            }
        }

        return completed;
    }

    // Check if pipeline can issue new operation
    bool can_issue(int current_cycle) const {
        if (work_rate)
            return work_until < (std::int64_t(current_cycle) + 1) * pipeline_width;
        return instances->available(current_cycle) >= 0;
    }

    // Fractional occupancy within a core cycle lets independent short requests
    // share the component capacity without rounding each request up separately.
    int issue_work(int node_id, int cycle, int elements, int rate_override, int tail_override,
                   double* service_cycles = nullptr) {
        if (!work_rate || !can_issue(cycle) || elements <= 0)
            throw std::logic_error("invalid CU component admission");
        const int rate = rate_override > 0 ? rate_override : pipeline_width;
        const int tail = tail_override >= 0 ? tail_override : pipeline_latency;
        const auto units = 1 + (std::int64_t(elements) * pipeline_width - 1) / rate;
        if (service_cycles) *service_cycles += static_cast<double>(units) / pipeline_width;
        work_until = std::max(work_until, std::int64_t(cycle) * pipeline_width) + units;
        const auto ready = 1 + (work_until - 1) / pipeline_width + tail;
        if (ready > std::numeric_limits<int>::max())
            throw std::overflow_error("CU component completion exceeds the cycle range");
        enqueue_completion(node_id, 0, static_cast<int>(ready));
        return instance_base;
    }

    // Issue a new operation (appends to back, maintains FIFO order)
    int issue_node(int node_id, int subop_index, int current_cycle, int issue_span_override = -1,
                    int result_latency = -1, int instance = -1, double* service_cycles = nullptr) {
        if (instance < 0) instance = instances->available(current_cycle);
        if (instance < 0) throw std::logic_error("issuing to a busy FU");
        int issue_span;
        if (issue_span_override > 0) {
            issue_span = issue_span_override;
        } else {
            issue_span = (pipeline_throughput + pipeline_width - 1) / pipeline_width;
        }
        if (issue_span < 1) issue_span = 1;
        if (service_cycles) *service_cycles += issue_span;

        int start_cycle = current_cycle + issue_span;
        int complete_cycle = result_latency >= 0 ? current_cycle + result_latency
                                                 : start_cycle + pipeline_latency;
        enqueue_completion(node_id, subop_index, complete_cycle);
        instances->reserve(instance, start_cycle);
        return instance_base + instance;
    }

private:
    std::int64_t work_until = 0;

    void enqueue_completion(int node_id, int subop_index, int cycle) {
        auto position = pipeline_executing_nodes.end();
        while (position != pipeline_executing_nodes.begin() &&
               std::get<2>(*std::prev(position)) > cycle) --position;
        pipeline_executing_nodes.emplace(position, node_id, subop_index, cycle);
    }
};

} // namespace GTSim

#endif // PIPELINE_H
