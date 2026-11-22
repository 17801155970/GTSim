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
        return instances->available(current_cycle) >= 0;
    }

    // Issue a new operation (appends to back, maintains FIFO order)
    int issue_node(int node_id, int subop_index, int current_cycle, int issue_span_override = -1,
                    int result_latency = -1, int instance = -1) {
        if (instance < 0) instance = instances->available(current_cycle);
        if (instance < 0) throw std::logic_error("issuing to a busy FU");
        int issue_span;
        if (issue_span_override > 0) {
            issue_span = issue_span_override;
        } else {
            issue_span = (pipeline_throughput + pipeline_width - 1) / pipeline_width;
        }
        if (issue_span < 1) issue_span = 1;

        int start_cycle = current_cycle + issue_span;
        int complete_cycle = result_latency >= 0 ? current_cycle + result_latency
                                                 : start_cycle + pipeline_latency;
        auto position = pipeline_executing_nodes.end();
        while (position != pipeline_executing_nodes.begin() &&
               std::get<2>(*std::prev(position)) > complete_cycle) --position;
        pipeline_executing_nodes.emplace(position, node_id, subop_index, complete_cycle);
        instances->reserve(instance, start_cycle);
        return instance_base + instance;
    }
};

} // namespace GTSim

#endif // PIPELINE_H
