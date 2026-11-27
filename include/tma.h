#ifndef TMA_H
#define TMA_H

#include "dag_node.h"
#include "memory.h"
#include <deque>
#include <vector>

namespace GTSim {

struct TMARequest {
    DAGNode* node;
    L2Cache* destination;
    bool is_write;
    int ready_cycle;
    int issue_rate_bytes_per_cycle;
    std::int64_t credit_bytes;
    size_t next_request;
    std::vector<GlobalMemoryRequest> requests;
};

class TMAUnit {
public:
    TMAUnit(int setup_latency, int issue_interval, int issue_rate_bytes_per_cycle)
        : setup_latency_cycles(setup_latency),
          issue_interval_cycles(issue_interval),
          issue_rate_bytes_per_cycle(issue_rate_bytes_per_cycle) {}

    int get_issue_interval(const DAGNode* node) const {
        if (node && node->issue_interval > 0) return node->issue_interval;
        if (node && node->tma_issue_interval >= 0) {
            return node->tma_issue_interval;
        }
        return issue_interval_cycles;
    }

    int enqueue(DAGNode* node, int current_cycle, L2Cache* l2) {
        l2 = l2->entry_for(*node);
        std::vector<GlobalMemoryRequest> requests;
        if (node->coalesce_copy_command) {
            requests = l2->get_dram_requests(*node, std::nullopt);
        } else {
            int subops = l2->get_subop_count(*node);
            for (int subop = 0; subop < subops; ++subop) {
                auto batch = l2->get_dram_requests(*node, subop);
                requests.insert(requests.end(), batch.begin(), batch.end());
            }
        }
        if (requests.empty()) requests.push_back({{node->matrix_id, 0}, l2->transaction_segment_bytes(*node)});

        int node_setup = node->tma_setup_latency >= 0 ? node->tma_setup_latency
                                                      : setup_latency_cycles;
        int node_issue_rate = node->tma_issue_rate_bytes_per_cycle >= 0
                                  ? node->tma_issue_rate_bytes_per_cycle
                                  : issue_rate_bytes_per_cycle;
        TMARequest req{
            node, l2,
            node->op_type == OpType::CP_SRAM2DRAM_TMA,
            current_cycle + node_setup,
            node_issue_rate,
            0,
            0,
            std::move(requests)
        };
        setup_queue.push_back(std::move(req));
        return static_cast<int>(setup_queue.back().requests.size());
    }

    std::vector<int> step(int current_cycle) {
        std::vector<int> issued_complete;
        while (!setup_queue.empty() && setup_queue.front().ready_cycle <= current_cycle) {
            pending_queue.push_back(std::move(setup_queue.front()));
            setup_queue.pop_front();
        }

        if (!active_valid && !pending_queue.empty()) {
            active = std::move(pending_queue.front());
            pending_queue.pop_front();
            active_valid = true;
        }

        if (!active_valid) {
            return issued_complete;
        }

        active.credit_bytes += active.issue_rate_bytes_per_cycle;

        while (active.next_request < active.requests.size()) {
            const auto& request = active.requests[active.next_request];
            if (active.credit_bytes < request.bytes) break;
            if (!active.destination->enqueue_source_request(*active.node, active.is_write, request)) {
                // Keep only the progress that lets the head request finish on
                // the next service cycle. A stalled port cannot bank a burst.
                active.credit_bytes = std::max(0, request.bytes - active.issue_rate_bytes_per_cycle);
                break;
            }
            active.credit_bytes -= request.bytes;
            active.next_request++;
        }

        if (active.next_request >= active.requests.size()) {
            issued_complete.push_back(active.node->id);
            active_valid = false;
        }
        return issued_complete;
    }

private:
    int setup_latency_cycles;
    int issue_interval_cycles;
    int issue_rate_bytes_per_cycle;
    std::deque<TMARequest> setup_queue;
    std::deque<TMARequest> pending_queue;
    TMARequest active{};
    bool active_valid = false;
};

} // namespace GTSim

#endif // TMA_H
