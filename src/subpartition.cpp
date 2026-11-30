#include "subpartition.h"
#include "noc.h"
#include <algorithm>
#include <utility>
#include <cstdio>

namespace GTSim {

static bool is_l2_dram_op(const DAGNode* node) {
    return node->op_type == OpType::LD_DRAM2REG ||
           node->op_type == OpType::ST_REG2DRAM ||
           node->op_type == OpType::CP_DRAM2SRAM ||
           node->op_type == OpType::CP_SRAM2DRAM;
}

static bool is_memory_op(const DAGNode* node) {
    return node->op_type == OpType::LD_SRAM2REG ||
           node->op_type == OpType::LD_SRAM2REG_DSM ||
           node->op_type == OpType::ST_REG2SRAM ||
           node->op_type == OpType::ST_REG2SRAM_DSM ||
           node->op_type == OpType::TCGEN05_LD ||
           node->op_type == OpType::TCGEN05_ST ||
           node->op_type == OpType::CP_SRAM2TMEM ||
           is_l2_dram_op(node);
}

static int compute_chunk_bytes(const DAGNode* node, int subop_index, int throughput_bytes) {
    int total_bytes = node->tile.r * node->tile.c * node->element_size_bytes();
    int offset = subop_index * throughput_bytes;
    int remaining = total_bytes - offset;
    if (remaining <= 0) return 0;
    return std::min(throughput_bytes, remaining);
}

static int get_pipeline_throughput(const Subpartition* sp, const std::string& name) {
    for (auto* pipe : sp->pipelines) {
        if (pipe->pipeline_name == name) {
            return pipe->pipeline_throughput;
        }
    }
    return 1;
}

void Subpartition::wake(DAGNode* child, int cycle) {
    if (--child->remaining_deps == 0) {
        child->ready_cycle = cycle + dependency_wakeup_cycles;
        (*node_id_to_sp)[child->id]->sp_scheduler->enqueue_ready(child);
    }
}

void Subpartition::emit(DAGNode* node, NodeEvent event, int cycle) {
    int& timestamp = node->event_cycles[static_cast<int>(event)];
    if (timestamp >= 0) return;
    timestamp = cycle;
    for (const auto& edge : node->event_edges) {
        if (edge.event == event) {
            auto* owner = node_id_to_sp->at(edge.target);
            wake(owner->sp_scheduler->node_dict.at(edge.target), cycle);
        }
    }
}

void Subpartition::complete_node(DAGNode* node, int current_cycle) {
    if (node->finished) {
        return;
    }
    (*sp_scheduler->scoreboard)[node->id] = 1;
    node->finished = true;
    node->end = current_cycle;
    if (completed_node_count) {
        ++(*completed_node_count);
    }
    if (sp_scheduler->tmem_unit) {
        sp_scheduler->tmem_unit->on_complete(node);
    }

    // Count register usage
    sp_register->register_totally_used += node->register_change;

    emit(node, NodeEvent::OperandsRead, current_cycle);
    emit(node, NodeEvent::ResultReady, current_cycle);
    for (auto* child : node->children) wake(child, current_cycle);
}

void Subpartition::resolve_issue_dependencies(DAGNode* node, int current_cycle) {
    if (node->issue_release_cycle >= 0) {
        return;
    }
    node->issue_release_cycle = current_cycle;

    for (auto* child : node->issue_children) wake(child, current_cycle);
}

bool Subpartition::handle_memory_completion(int node_id, int current_cycle) {
    auto it = sp_scheduler->node_dict.find(node_id);
    if (it != sp_scheduler->node_dict.end()) {
        DAGNode* node = it->second;
        if (node->pending_transactions > 0) {
            node->pending_transactions--;
            if (node->pending_transactions > 0) {
                return false;
            }
        }
        complete_node(node, current_cycle);
        pending_memory_ops.erase(node_id);
        return true;
    }
    return false;
}

void Subpartition::handle_tma_issue_complete(int node_id, int current_cycle) {
    auto it = sp_scheduler->node_dict.find(node_id);
    if (it == sp_scheduler->node_dict.end()) {
        return;
    }
    DAGNode* node = it->second;
    node->tma_issue_complete_cycle = current_cycle;
    emit(node, NodeEvent::TransactionsIssued, current_cycle);
}

MemoryRequest Subpartition::prepare_memory(DAGNode* node, int bytes, int bank_conflict, int ready_cycle,
                                           std::optional<GlobalMemoryRequest> source,
                                           Memory* sram, Memory* tmem, L2Cache* cache) {
    MemoryRequest request;
    request.node = node;
    request.bytes = bytes;
    request.bank_conflict = bank_conflict;
    request.ready_cycle = ready_cycle;
    request.source = std::move(source);
    if (request.source) {
        request.cache = cache->entry_for(*node);
        request.write = node->op_type == OpType::ST_REG2DRAM || node->op_type == OpType::CP_SRAM2DRAM;
        return request;
    }
    const auto op = node->op_type;
    request.write = op == OpType::ST_REG2SRAM || op == OpType::ST_REG2SRAM_DSM ||
                    op == OpType::TCGEN05_ST || op == OpType::CP_SRAM2TMEM;
    if (op == OpType::LD_SRAM2REG_DSM || op == OpType::ST_REG2SRAM_DSM) {
        request.noc = noc;
        request.destination = node->target_sm_id >= 0 ? node->target_sm_id : owning_sm_id;
    } else if (op == OpType::LD_SRAM2REG || op == OpType::ST_REG2SRAM) {
        if (noc && node->target_sm_id >= 0 && node->target_sm_id != owning_sm_id) {
            if (noc->same_cluster(owning_sm_id, node->target_sm_id)) {
                request.noc = noc;
                request.destination = node->target_sm_id;
                return request;
            }
            static bool warned[2] = {false, false};
            if (!warned[request.write]) {
                std::fprintf(stderr, "[NoC] Warning: cross-cluster remote SRAM access rejected "
                    "(SM %d -> SM %d). Falling back to local SRAM.\n", owning_sm_id, node->target_sm_id);
                warned[request.write] = true;
            }
        }
        request.port = sram;
    } else if (op == OpType::TCGEN05_LD || op == OpType::TCGEN05_ST || op == OpType::CP_SRAM2TMEM) {
        request.port = tmem;
    }
    request.service_penalty = request.port == tmem && request.write ? tmem_write_extra_latency_cycles : bank_conflict;
    return request;
}

Admission Subpartition::try_enqueue_memory(const MemoryRequest& request, int current_cycle) {
    if (current_cycle < request.ready_cycle) return Admission::NotReady;
    auto* node = request.node;
    Admission result = Admission::Unavailable;
    if (request.cache) {
        if (l2_issue_cycle != current_cycle) {
            l2_issue_cycle = current_cycle;
            l2_issue_count = 0;
        }
        if (l2_max_transactions_per_cycle > 0 && l2_issue_count >= l2_max_transactions_per_cycle)
            return Admission::IssueLimit;
        result = request.cache->enqueue_source_request_result(*node, request.write, *request.source);
        if (result == Admission::Accepted) ++l2_issue_count;
    } else if (request.port) {
        if (request.port->is_full(request.write)) return Admission::IngressFull;
        if (request.port->enqueue(node->id, request.bytes, current_cycle, request.service_penalty, request.write))
            result = Admission::Accepted;
    } else if (request.noc) {
        if (request.noc->is_full()) return Admission::IngressFull;
        if (request.noc->enqueue(node->id, owning_sm_id, request.destination, request.bytes,
                                 request.write, request.bank_conflict, current_cycle))
            result = Admission::Accepted;
    }
    if (result == Admission::Accepted && ++node->accepted_transactions == node->expected_requests)
        emit(node, NodeEvent::TransactionsIssued, current_cycle);
    return result;
}

std::vector<int> Subpartition::step(int current_cycle, Memory* sram, Memory* tmem_mem,
                                    L2Cache* l2) {
    if (l2_issue_cycle != current_cycle) {
        l2_issue_cycle = current_cycle;
        l2_issue_count = 0;
    }
    std::vector<int> non_memory_completions;

    while (!pending_reads.empty() && pending_reads.begin()->first <= current_cycle) {
        emit(pending_reads.begin()->second, NodeEvent::OperandsRead, current_cycle);
        pending_reads.erase(pending_reads.begin());
    }

    // Step -1: Retry deferred 2-CTA UMMA completions when peer completion arrives.
    if (!deferred_tmem_pair_completions.empty() && sp_scheduler->tmem_unit) {
        std::vector<int> still_deferred;
        still_deferred.reserve(deferred_tmem_pair_completions.size());
        for (int node_id : deferred_tmem_pair_completions) {
            auto it = sp_scheduler->node_dict.find(node_id);
            if (it == sp_scheduler->node_dict.end()) {
                continue;
            }
            if (sp_scheduler->tmem_unit->consume_release_token(node_id)) {
                complete_node(it->second, current_cycle);
                non_memory_completions.push_back(node_id);
            } else {
                still_deferred.push_back(node_id);
            }
        }
        deferred_tmem_pair_completions.swap(still_deferred);
    }

    // Step 0: Complete barrier nodes
    while (!barrier_queue.empty()) {
        const auto& [complete_cycle, node_id] = *barrier_queue.begin();
        if (current_cycle < complete_cycle) break;
        auto it = sp_scheduler->node_dict.find(node_id);
        if (it != sp_scheduler->node_dict.end()) {
            complete_node(it->second, current_cycle);
            non_memory_completions.push_back(node_id);
        }
        barrier_queue.erase(barrier_queue.begin());
    }
    // Keep the original SRAM-before-cache phase and global insertion order
    // within each phase. A full resource is inspected once, not once per waiter.
    auto retry = [&](const MemoryRequest& request) {
        auto result = try_enqueue_memory(request, current_cycle);
        if (result == Admission::Accepted) {
            pending_memory_ops[request.node->id] = request.node->op;
            if (request.node->op_type == OpType::LD_SRAM2REG || request.node->op_type == OpType::LD_SRAM2REG_DSM)
                sp_scheduler->throttle_sram_issue(current_cycle + request.bank_conflict);
        }
        return result;
    };
    retry_queue_sram.drain(current_cycle, group_memory_retries, retry);
    retry_queue_l2.drain(current_cycle, group_memory_retries, retry);

    // Step 2: Step pipelines
    std::vector<std::pair<int, int>> all_completed;
    for (auto* pipe : pipelines) {
        auto completed = pipe->step(current_cycle);
        all_completed.insert(all_completed.end(), completed.begin(), completed.end());
    }

    // Step 3: Handle completed pipeline executions
    for (const auto& [node_id, subop_index] : all_completed) {
        auto it = sp_scheduler->node_dict.find(node_id);
        if (it == sp_scheduler->node_dict.end()) continue;

        DAGNode* node = it->second;

        // Use enum for fast dispatch
        if (is_memory_op(node)) {
            int bytes_val = 0;
            if (!node->sram_subop_bytes.empty()) {
                bytes_val = node->sram_subop_bytes.at(subop_index);
            } else if (node->op_type == OpType::CP_SRAM2TMEM ||
                       node->op_type == OpType::TCGEN05_LD ||
                       node->op_type == OpType::TCGEN05_ST) {
                // Bulk one-shot TMEM transfer size in bytes.
                bytes_val = node->tile.r * node->tile.c * node->element_size_bytes();
            } else {
                int throughput_bytes = get_pipeline_throughput(this, node->execution_pipeline);
                bytes_val = compute_chunk_bytes(node, subop_index, throughput_bytes);
            }

            int bank_conflict_factor = node->sram_bank_penalties.empty() ? 0 : node->sram_bank_penalties.at(subop_index);
            int setup_latency = 0;
            if (is_memory_op(node)) {
                setup_latency = std::max(0, node->setup_latency);
            }

            if (is_l2_dram_op(node)) {
                auto* entry = l2->entry_for(*node);
                auto requests = entry->get_dram_requests(*node, subop_index);
                if (requests.empty())
                    requests.push_back({{node->matrix_id, 0}, entry->transaction_segment_bytes(*node)});
                for (auto& source : requests) {
                    auto request = prepare_memory(node, source.bytes, bank_conflict_factor,
                        current_cycle + setup_latency, std::move(source), sram, tmem_mem, l2);
                    if (setup_latency == 0 && try_enqueue_memory(request, current_cycle) == Admission::Accepted)
                        pending_memory_ops[node->id] = node->op;
                    else
                        retry_queue_l2.push(std::move(request));
                }
                continue;
            }

            auto request = prepare_memory(node, bytes_val, bank_conflict_factor, current_cycle + setup_latency,
                                          std::nullopt, sram, tmem_mem, l2);
            bool success = setup_latency == 0 && try_enqueue_memory(request, current_cycle) == Admission::Accepted;
            if (success) {
                pending_memory_ops[node->id] = node->op;
                if (node->op_type == OpType::LD_SRAM2REG || node->op_type == OpType::LD_SRAM2REG_DSM ||
                    node->op_type == OpType::CP_SRAM2TMEM)
                    sp_scheduler->throttle_sram_issue(current_cycle + bank_conflict_factor);
            } else {
                retry_queue_sram.push(std::move(request));
            }
        } else {
            if (node->pending_transactions > 0) {
                node->pending_transactions--;
            }
            if (node->pending_transactions <= 0) {
                if (sp_scheduler->tmem_unit &&
                    node->op_type == OpType::TCGEN05_MMA &&
                    !sp_scheduler->tmem_unit->on_mma_completion_arrival(node)) {
                    deferred_tmem_pair_completions.push_back(node_id);
                    continue;
                }
                complete_node(node, current_cycle);
                non_memory_completions.push_back(node_id);
            }
        }
    }

    // Schedule new nodes (uses O(1) event-driven warp residency checks)
    auto issued = sp_scheduler->schedule(current_cycle, pipelines, sram, l2);
    for (auto* node : issued) {
        if (node->op_type == OpType::BARRIER) {
            int latency = node->result_latency >= 0 ? node->result_latency : std::max(1, node->setup_latency);
            barrier_queue.emplace(current_cycle + latency, node->id);
        }
        emit(node, NodeEvent::CommandAccepted, current_cycle);
        if (node->issue_done && node->op_type != OpType::CP_DRAM2SRAM_TMA &&
            node->op_type != OpType::CP_SRAM2DRAM_TMA) {
            if (!is_memory_op(node)) emit(node, NodeEvent::TransactionsIssued, current_cycle);
            if (node->read_latency == 0) emit(node, NodeEvent::OperandsRead, current_cycle);
            if (node->read_latency > 0) pending_reads.emplace(current_cycle + node->read_latency, node);
        }
        if (node->issue_done) {
            resolve_issue_dependencies(node, current_cycle);
        }
    }

    return non_memory_completions;
}

} // namespace GTSim
