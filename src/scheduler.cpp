#include "scheduler.h"
#include <algorithm>

namespace GTSim {

static bool is_sram_read_op(const DAGNode* node);
static bool is_memory_op(const DAGNode* node);
static int memory_op_index(const DAGNode* node);
static bool is_tmem_op(const DAGNode* node);
static bool is_barrier_op(const DAGNode* node);
static bool is_tma_op(const DAGNode* node);

Pipeline* Scheduler::node_ready_and_pipe(DAGNode* node, int current_cycle,
                                         std::vector<Pipeline*>& pipelines,
                                         Memory* sram, L2Cache* l2) {
    (void)pipelines;
    (void)l2;
    if (node->finished) {
        return nullptr;
    }

    if (node->total_transactions > 0 &&
        node->next_transaction_index >= node->total_transactions) {
        return nullptr;  // All sub-ops already issued
    }

    // Check if node is ready (event-driven dependency tracking)
    if (node->remaining_deps > 0 || node->ready_cycle > current_cycle) {
        return nullptr;
    }

    // Check if node's warp is resident (O(1) flag check)
    if (!warp_is_resident[node->scheduler_slot]) {
        return nullptr;  // Warp's TB not resident, cannot issue
    }

    if (is_tmem_op(node)) {
        if (!tmem_unit || !tmem_unit->can_issue(node, current_cycle)) {
            return nullptr;
        }
    }

    if (schedule_policy != SchedulePolicy::Component &&
        is_sram_read_op(node) && current_cycle < sram_next_issue_cycle) {
        return nullptr;
    }
    if (schedule_policy != SchedulePolicy::Component && is_memory_op(node) && node->setup_latency > 0) {
        int idx = memory_op_index(node);
        if (idx >= 0 &&
            node->warp_id >= 0 &&
            node->scheduler_slot < static_cast<int>(memory_next_issue_cycle[idx].size()) &&
            current_cycle < memory_next_issue_cycle[idx][node->scheduler_slot]) {
            return nullptr;
        }
    }

    // Check memory queue availability for ld/st operations (using enum for fast dispatch)
    switch (node->op_type) {
        case OpType::LD_SRAM2REG:
            if (sram->is_full(false)) {
                return nullptr;
            }
            break;
        case OpType::ST_REG2SRAM:
            if (sram->is_full(true)) {
                return nullptr;
            }
            break;
        case OpType::LD_SRAM2REG_DSM:
        case OpType::ST_REG2SRAM_DSM:
            break;
        case OpType::LD_DRAM2REG:
        case OpType::ST_REG2DRAM:
        case OpType::CP_DRAM2SRAM:
        case OpType::CP_SRAM2DRAM:
            break;
        default:
            break;
    }

    // Find pipeline using O(1) hash map lookup
    auto entry = pipeline_map.find(node->execution_pipeline);
    if (entry == pipeline_map.end()) return nullptr;
    Pipeline* pipe = entry->second;
    if (!pipe->can_issue(current_cycle)) {
        return nullptr;
    }

    return pipe;
}

std::pair<DAGNode*, Pipeline*> Scheduler::try_issue_from_warp(
    int warp_id, int current_cycle, std::vector<Pipeline*>& pipelines,
    Memory* sram, L2Cache* l2) {

    if (warp_id >= scheduler_warp_num) {
        return {nullptr, nullptr};
    }

    auto& ready_queue = ready_warp[warp_id];

    while (!ready_queue.empty()) {
        DAGNode* front = ready_queue.front();
        if (front->finished) {
            ready_queue.pop_front();
            continue;
        }
        if (front->total_transactions > 0 &&
            front->next_transaction_index >= front->total_transactions) {
            ready_queue.pop_front();
            continue;
        }
        break;
    }

    if (ready_queue.empty()) {
        return {nullptr, nullptr};
    }

    // Step 1: Try head first
    DAGNode* candidate_node = ready_queue.front();
    if (is_tma_op(candidate_node)) {
        if (!tma_unit) {
            return {nullptr, nullptr};
        }
        if (candidate_node->remaining_deps > 0 ||
            candidate_node->ready_cycle > current_cycle ||
            !warp_is_resident[candidate_node->scheduler_slot] ||
            !tma_ready(candidate_node, current_cycle)) {
            return {nullptr, nullptr};
        }
        ready_queue.pop_front();
        return {candidate_node, nullptr};
    }
    if (is_barrier_op(candidate_node)) {
        if (candidate_node->remaining_deps > 0 ||
            candidate_node->ready_cycle > current_cycle ||
            !warp_is_resident[candidate_node->scheduler_slot]) {
            return {nullptr, nullptr};
        }
        ready_queue.pop_front();
        return {candidate_node, nullptr};
    }
    if (candidate_node->participants > 1) {
        return {nullptr, nullptr};
    }
    Pipeline* pipe = node_ready_and_pipe(candidate_node, current_cycle, pipelines, sram, l2);

    if (pipe != nullptr) {
        ready_queue.pop_front();
        return {candidate_node, pipe};
    }

    // Step 2: Head is stalled - if O2 enabled, scan ready queue
    if (O2_enabled) {
        auto last_pipeline = last_issued_pipeline[warp_id];

        if (last_pipeline.has_value()) {
            for (size_t idx = 1; idx < ready_queue.size(); ++idx) {
                DAGNode* n = ready_queue[idx];
                if (is_barrier_op(n) &&
                    n->remaining_deps == 0 &&
                    n->ready_cycle <= current_cycle &&
                    warp_is_resident[n->scheduler_slot]) {
                    ready_queue.erase(ready_queue.begin() + static_cast<long>(idx));
                    return {n, nullptr};
                }
                if (is_tma_op(n) || n->participants > 1) continue;
                Pipeline* p = node_ready_and_pipe(n, current_cycle, pipelines, sram, l2);
                if (p != nullptr && n->execution_pipeline != last_pipeline.value()) {
                    ready_queue.erase(ready_queue.begin() + static_cast<long>(idx));
                    return {n, p};
                }
            }
        }

        for (size_t idx = 1; idx < ready_queue.size(); ++idx) {
            DAGNode* n = ready_queue[idx];
            if (is_barrier_op(n) &&
                n->remaining_deps == 0 &&
                n->ready_cycle <= current_cycle &&
                warp_is_resident[n->scheduler_slot]) {
                ready_queue.erase(ready_queue.begin() + static_cast<long>(idx));
                return {n, nullptr};
            }
            if (is_tma_op(n) || n->participants > 1) continue;
            Pipeline* p = node_ready_and_pipe(n, current_cycle, pipelines, sram, l2);
            if (p != nullptr) {
                ready_queue.erase(ready_queue.begin() + static_cast<long>(idx));
                return {n, p};
            }
        }
    }

    // Step 3: No ready nodes found in this warp
    return {nullptr, nullptr};
}

static bool is_l2_dram_op(const DAGNode* node) {
    return node->op_type == OpType::LD_DRAM2REG ||
           node->op_type == OpType::ST_REG2DRAM ||
           node->op_type == OpType::CP_DRAM2SRAM ||
           node->op_type == OpType::CP_SRAM2DRAM;
}

static bool is_sram_read_op(const DAGNode* node) {
    return node->op_type == OpType::LD_SRAM2REG ||
           node->op_type == OpType::LD_SRAM2REG_DSM ||
           node->op_type == OpType::CP_SRAM2TMEM;
}

static bool is_memory_op(const DAGNode* node) {
    return node->op_type == OpType::LD_SRAM2REG ||
           node->op_type == OpType::LD_SRAM2REG_DSM ||
           node->op_type == OpType::ST_REG2SRAM ||
           node->op_type == OpType::ST_REG2SRAM_DSM ||
           node->op_type == OpType::LD_DRAM2REG ||
           node->op_type == OpType::ST_REG2DRAM ||
           node->op_type == OpType::CP_DRAM2SRAM ||
           node->op_type == OpType::CP_SRAM2DRAM ||
           node->op_type == OpType::CP_DRAM2SRAM_TMA ||
           node->op_type == OpType::CP_SRAM2DRAM_TMA ||
           node->op_type == OpType::TCGEN05_LD ||
           node->op_type == OpType::TCGEN05_ST ||
           node->op_type == OpType::CP_SRAM2TMEM;
}

static bool is_tma_op(const DAGNode* node) {
    return node->op_type == OpType::CP_DRAM2SRAM_TMA ||
           node->op_type == OpType::CP_SRAM2DRAM_TMA;
}

static bool is_tmem_op(const DAGNode* node) {
    return TMEMUnit::is_tmem_op(node);
}

static int memory_op_index(const DAGNode* node) {
    switch (node->op_type) {
        case OpType::LD_SRAM2REG:
            return 0;
        case OpType::ST_REG2SRAM:
            return 1;
        case OpType::LD_SRAM2REG_DSM:
            return 2;
        case OpType::ST_REG2SRAM_DSM:
            return 3;
        case OpType::LD_DRAM2REG:
            return 4;
        case OpType::ST_REG2DRAM:
            return 5;
        case OpType::CP_DRAM2SRAM:
            return 6;
        case OpType::CP_SRAM2DRAM:
            return 7;
        case OpType::CP_SRAM2TMEM:
            return 8;
        case OpType::TCGEN05_LD:
            return 9;
        case OpType::TCGEN05_ST:
            return 10;
        default:
            return -1;
    }
}

static int ceil_div(int numerator, int denominator) {
    if (denominator <= 0) return 0;
    return (numerator + denominator - 1) / denominator;
}

static int compute_total_subops(const DAGNode* node, const Pipeline* pipe,
                                const L2Cache* l2) {
    if (std::holds_alternative<MatrixWork>(node->work)) {
        return node->matrix_quanta;
    }
    if (is_l2_dram_op(node)) {
        int count = l2->get_subop_count(*node);
        return (count > 0) ? count : 1;
    }

    if (!node->sram_subop_bytes.empty())
        return static_cast<int>(node->sram_subop_bytes.size());
    if (node->op_type == OpType::CP_SRAM2TMEM ||
        node->op_type == OpType::TCGEN05_LD ||
        node->op_type == OpType::TCGEN05_ST) {
        // Model TMEM moves as single bulk transfer transactions.
        return 1;
    }

    auto* vec = std::get_if<VectorWork>(&node->work);
    if (vec && pipe->work_rate) return 1;
    int elements = vec ? vec->elements : node->tile.element_count();
    int batch = node->batch_elements > 0 ? node->batch_elements : pipe->pipeline_throughput;
    return std::max(1, ceil_div(elements, batch));
}

void Scheduler::issue_node(DAGNode* node, Pipeline* pipe, int current_cycle,
                           Memory* sram, L2Cache* l2, int issue_span_override, int instance) {
    (void)sram;
    int warp_id = node->scheduler_slot;

    if (node->start == -1) {
        node->start = current_cycle;
    }
    if (node->issue_cycle < 0) {
        node->issue_cycle = current_cycle;
    }
    if (is_tmem_op(node) && tmem_unit) {
        tmem_unit->on_issue(node, current_cycle);
    }
    if (schedule_policy != SchedulePolicy::Component) {
        dispatch_cycle = current_cycle;
        last_issued_warp = warp_id;
        last_issue_cycle[warp_id] = current_cycle;
        last_issued_pipeline[warp_id] = node->execution_pipeline;
    }

    if (node->op_type == OpType::BARRIER) {
        if (node->total_transactions == 0) {
            node->total_transactions = 1;
            node->pending_transactions = 1;
            node->next_transaction_index = 1;
        }
        node->issue_done = true;
        return;
    }

    if (is_tma_op(node)) {
        if (node->total_transactions == 0 && tma_unit) {
            int count = tma_unit->enqueue(node, current_cycle, l2);
            node->total_transactions = count;
            node->pending_transactions = count;
            node->next_transaction_index = count;
        }
        if (tma_unit) {
            tma_next_issue_cycle[warp_id] =
                current_cycle + tma_unit->get_issue_interval(node);
        }
        if (copy_entries) {
            int entry = copy_entries->available(current_cycle);
            copy_entries->reserve(entry, tma_next_issue_cycle[warp_id]);
            node->first_fu_instance = entry;
        } else {
            node->first_fu_instance = subpartition_id;
        }
        // Resolve issue dependencies as soon as the TMA node is issued/enqueued.
        node->issue_done = true;
        return;
    }

    if (node->total_transactions == 0) {
        node->total_transactions = compute_total_subops(node, pipe, l2);

        if (is_memory_op(node)) {
            if (is_l2_dram_op(node)) {
                node->pending_transactions = l2->entry_for(*node)->get_total_transaction_count(*node);
            } else {
                node->pending_transactions = node->total_transactions;
            }
        } else {
            node->pending_transactions = node->total_transactions;
        }
        node->expected_requests = node->pending_transactions;
        node->next_transaction_index = 0;
    }

    int subop_index = node->next_transaction_index;
    node->next_transaction_index++;

    if (!is_memory_op(node) && issue_span_override < 0 && node->setup_latency > 0) {
        issue_span_override = node->setup_latency;
    }
    if (node->issue_interval > 0) issue_span_override = node->issue_interval;
    int selected = pipe->work_rate
        ? pipe->issue_work(node->id, current_cycle, node->execution_elements,
                           node->service_elements_per_cycle, node->service_tail_cycles, &node->fu_service_cycles)
        : pipe->issue_node(node->id, subop_index, current_cycle, issue_span_override,
                           node->result_latency, instance, &node->fu_service_cycles);
    if (subop_index == 0) node->first_fu_instance = selected;
    if (node->total_transactions > 1 && pipe->instances->multiple())
        node->batch_fu_instances.push_back(selected);
    if (!node->matrix_accumulator_ready.empty())
        node->matrix_accumulator_ready[subop_index % node->matrix_accumulator_ready.size()] =
            current_cycle + node->result_latency + dependency_wakeup_cycles;
    if (schedule_policy != SchedulePolicy::Component && is_memory_op(node) && node->setup_latency > 0) {
        int idx = memory_op_index(node);
        if (idx >= 0) {
            throttle_memory_issue(idx, warp_id, current_cycle + node->setup_latency);
        }
    }

    if (node->next_transaction_index < node->total_transactions) {
        int delay = 1;
        if (node->setup_latency > 0) {
            delay = node->setup_latency;
        }
        node->ready_cycle = current_cycle + delay;
        if (!node->matrix_accumulator_ready.empty())
            node->ready_cycle = std::max(node->ready_cycle,
                node->matrix_accumulator_ready[node->next_transaction_index % node->matrix_accumulator_ready.size()]);
        enqueue_ready(node);
    } else {
        node->issue_done = true;
    }

    // Track progress for reporting
}

static int fragment_issue_span(const DAGNode* node, const Pipeline* pipe) {
    int elements = node->tile.r * node->tile.c;
    int denom = std::max(1, pipe->pipeline_width);
    return std::max(1, ceil_div(elements, denom));
}

std::vector<DAGNode*> Scheduler::try_issue_collective(DAGNode* leader, int cycle,
        std::vector<Pipeline*>& pipelines, Memory* sram, L2Cache* l2) {
    const auto& members = leader->collective_members;
    std::vector<Pipeline*> pipes;
    std::vector<int> instances;
    for (auto* n : members) {
        auto* peer = peer_schedulers->at(n->warp_id % peer_schedulers->size());
        if (peer->dispatch_cycle == cycle) return {};
        auto& queue = peer->ready_warp.at(n->scheduler_slot);
        // Independent collectives can become ready in a different order on each warp.
        auto it = std::find_if(queue.begin(), queue.end(), [&](auto* candidate) {
            return candidate == n || candidate->participants == 1;
        });
        if (it == queue.end() || *it != n) return {};
        peer->ensure_pipeline_map();
        auto* pipe = peer->node_ready_and_pipe(n, cycle, pipelines, sram, l2);
        if (!pipe) return {};
        pipes.push_back(pipe);
        // All fragments reaching the same pool co-issue on one instance of this instruction.
        instances.push_back(pipe->instances->available(cycle));
    }
    int span = leader->issue_interval;
    if (!span) {
        for (size_t i = 0; i < members.size(); ++i)
            span = std::max(span, fragment_issue_span(members[i], pipes[i]));
    }
    for (size_t i = 0; i < members.size(); ++i) {
        auto* n = members[i];
        auto* peer = peer_schedulers->at(n->warp_id % peer_schedulers->size());
        auto& queue = peer->ready_warp[n->scheduler_slot];
        queue.erase(std::find(queue.begin(), queue.end(), n));
        peer->issue_node(n, pipes[i], cycle, sram, l2, span, instances[i]);
    }
    return members;
}

static bool is_barrier_op(const DAGNode* node) {
    return node->op_type == OpType::BARRIER;
}

std::vector<DAGNode*> Scheduler::dispatch_components(int cycle, std::vector<Pipeline*>& pipelines,
                                                     Memory* sram, L2Cache* l2) {
    std::vector<DAGNode*> accepted;
    // Examine each ready request once. A busy component leaves other components free to admit work.
    for (size_t count = component_ready.size(); count > 0; --count) {
        auto* node = component_ready.front();
        component_ready.pop_front();
        if (node->finished || node->issue_done) continue;
        if (node->ready_cycle > cycle) {
            component_ready.push_back(node);
            continue;
        }
        Pipeline* pipe = nullptr;
        bool available = false;
        if (is_tma_op(node)) available = tma_unit && tma_ready(node, cycle);
        else if (is_barrier_op(node)) available = true;
        else available = (pipe = node_ready_and_pipe(node, cycle, pipelines, sram, l2)) != nullptr;
        if (available) {
            issue_node(node, pipe, cycle, sram, l2);
            accepted.push_back(node);
        } else {
            component_ready.push_back(node);
        }
    }
    return accepted;
}

std::vector<DAGNode*> Scheduler::schedule(int current_cycle, std::vector<Pipeline*>& pipelines,
                                          Memory* sram, L2Cache* l2) {
    ensure_pipeline_map();
    if (schedule_policy == SchedulePolicy::Component)
        return dispatch_components(current_cycle, pipelines, sram, l2);

    // Residency changes only at TB dispatch/retire. Reuse the event-maintained
    // candidate list instead of rebuilding it by scanning every warp each cycle.
    if (dispatch_cycle == current_cycle || resident_warps.empty()) {
        // No warps assigned to this subpartition
        return {};
    }

    for (int slot : resident_warps) {
        for (auto* leader : ready_warp[slot]) {
            if (leader->participants == 1) break;
            if (leader->collective_members.empty()) continue;
            auto issued = try_issue_collective(leader, current_cycle, pipelines, sram, l2);
            if (!issued.empty()) return issued;
        }
    }

    if (schedule_policy == SchedulePolicy::RR) {
        int count = static_cast<int>(resident_warps.size());
        if (count > 0) {
            int start = rr_cursor % count;
            for (int i = 0; i < count; ++i) {
                int idx = (start + i) % count;
                int warp_id = resident_warps[idx];
                auto [node, pipe] = try_issue_from_warp(warp_id, current_cycle, pipelines, sram, l2);
                if (node != nullptr) {
                    issue_node(node, pipe, current_cycle, sram, l2);
                    rr_cursor = (idx + 1) % count;
                    return {node};
                }
            }
        }
    } else {
        // Build priority list: warps sorted by last_issue_cycle (oldest first)
        std::vector<int> ranked_warps = resident_warps;
        std::sort(ranked_warps.begin(), ranked_warps.end(),
                  [this](int a, int b) { return last_issue_cycle[a] < last_issue_cycle[b]; });

        // Step 1: GTO - Try the warp that issued last cycle (Greedy part)
        if (last_issued_warp != -1 &&
            warp_is_resident[last_issued_warp]) {
            auto [node, pipe] = try_issue_from_warp(last_issued_warp, current_cycle, pipelines, sram, l2);
            if (node != nullptr) {
                // Successfully issued from same warp - continue for locality
                issue_node(node, pipe, current_cycle, sram, l2);
                return {node};
            }
        }

        // Step 2: GTO - Cannot continue from last warp, try other warps in order of staleness
        for (int warp_id : ranked_warps) {
            auto [node, pipe] = try_issue_from_warp(warp_id, current_cycle, pipelines, sram, l2);
            if (node != nullptr) {
                // Successfully issued from this warp
                issue_node(node, pipe, current_cycle, sram, l2);
                return {node};
            }
        }
    }

    // Step 3: No warp in this subpartition could issue - cycle is stalled
    return {};
}

} // namespace GTSim
