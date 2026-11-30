#include "gpu.h"
#include <set>
#include <tuple>

namespace GTSim {

// Route a completed remote access back to the originating subpartition
static void route_completion_to_origin(int node_id, int src_sm_id,
                                        int current_cycle,
                                        std::vector<Subpartition*>* node_id_to_sp,
                                        std::vector<SM*>& sms) {
    if (!node_id_to_sp || node_id < 0 ||
        node_id >= static_cast<int>(node_id_to_sp->size())) {
        return;
    }
    auto* sp = (*node_id_to_sp)[node_id];
    if (!sp) return;

    bool finished = sp->handle_memory_completion(node_id, current_cycle);
    if (finished && src_sm_id >= 0 &&
        src_sm_id < static_cast<int>(sms.size())) {
        sms[src_sm_id]->on_node_complete(node_id);
    }
}

static bool enqueue_forward_to_destination_sram(
    const NoCRequest& req, int current_cycle, std::vector<SM*>& sms,
    std::unordered_multimap<int, NoCPendingEntry>& pending_remote_reads,
    std::unordered_multimap<int, NoCPendingEntry>& pending_remote_writes) {
    int dst = req.dst_sm_id;
    if (dst < 0 || dst >= static_cast<int>(sms.size())) {
        return true;
    }

    bool enqueued = sms[dst]->sram->enqueue(req.node_id, req.bytes, current_cycle,
                                            req.bank_conflict, req.is_write);
    if (!enqueued) {
        return false;
    }

    NoCPendingEntry entry{req.node_id, req.src_sm_id, req.dst_sm_id,
                          req.bytes, req.bank_conflict};
    if (req.is_write) {
        pending_remote_writes.insert({req.node_id, entry});
    } else {
        pending_remote_reads.insert({req.node_id, entry});
    }
    return true;
}

void GPU::dispatch_blocks(int cycle) {
    if (pending_blocks.empty()) return;
    auto available = [cycle](const SM* sm) {
        return std::array<int,5>{sm->max_resident_tbs - static_cast<int>(sm->resident_tb_ids.size()),
            sm->capacity.warps - sm->used.warps, sm->capacity.register_bytes - sm->used.register_bytes,
            sm->capacity.shared_bytes - sm->used.shared_bytes,
            sm->tb_dispatch_ready.empty() || sm->tb_dispatch_ready.front() <= cycle};
    };
    bool changed = last_pending_count != pending_blocks.size() || admission_state.size() != sms.size();
    for (size_t i = 0; !changed && i < sms.size(); ++i)
        changed = admission_state[i] != available(sms[i]);
    // All remaining blocks failed the last search. Their fixed requirements
    // cannot fit until a CU's free capacity or dispatch eligibility changes.
    if (!changed) return;
    ++dispatch_searches;
    // Admission can only consume resources within this call. Once a placement
    // class cannot fit on any CU, later blocks of that class cannot fit either.
    // Recheck next cycle, when a retirement or dispatch deadline may free a CU.
    std::set<std::tuple<int,int,int,int>> blocked;
    for (auto it = pending_blocks.begin(); it != pending_blocks.end();) {
        int block = it->first;
        auto* original = sms[it->second];
        auto& nodes = original->tb_to_nodes.at(block);
        auto [cached, inserted] = pending_placement_hints.try_emplace(block, -1);
        if (inserted)
            for (auto* node : nodes) if (node->placement_hint >= 0) cached->second = node->placement_hint;
        int hint = cached->second;
        const auto& need = original->requirements.at(block);
        auto key = std::make_tuple(hint, need.warps, need.register_bytes, need.shared_bytes);
        if (blocked.count(key)) { ++it; continue; }
        SM* target = nullptr;
        for (int offset = 0; offset < num_sms; ++offset) {
            auto* candidate = sms[(next_dispatch_cu + offset) % num_sms];
            if (hint >= 0 && candidate->sm_id != hint) continue;
            if (!candidate->tb_dispatch_ready.empty() && candidate->tb_dispatch_ready.front() > cycle) continue;
            if (candidate->fits(need)) { target = candidate; break; }
        }
        if (!target) { blocked.insert(key); ++it; continue; }
        target->requirements[block] = need;
        if (target != original) {
            target->tb_to_nodes[block] = nodes;
            target->tb_remaining_count[block] = static_cast<int>(nodes.size());
            for (auto* node : nodes) {
                auto* old = node_id_to_sp->at(node->id)->sp_scheduler;
                old->block_nodes.erase(block);
                old->node_dict.erase(node->id);
                auto* sp = target->sps[node->warp_id % target->sps.size()];
                sp->sp_scheduler->node_dict[node->id] = node;
                sp->sp_scheduler->block_nodes[block][node->warp_id].push_back(node);
                node_id_to_sp->at(node->id) = sp;
                node_id_to_sm->at(node->id) = node->sm_id = target->sm_id;
                target->node_id_to_tb_id[node->id] = block;
                original->node_id_to_tb_id.erase(node->id);
            }
            original->tb_to_nodes.erase(block);
            original->tb_remaining_count.erase(block);
        }
        target->admit(block, cycle);
        if (!target->tb_dispatch_ready.empty()) target->tb_dispatch_ready.pop_front();
        next_dispatch_cu = (target->sm_id + 1) % num_sms;
        pending_placement_hints.erase(block);
        it = pending_blocks.erase(it);
    }
    admission_state.clear();
    for (const auto* sm : sms) admission_state.push_back(available(sm));
    last_pending_count = pending_blocks.size();
}

void GPU::step(int current_cycle) {
    // Step from memory toward the CU so lower-level completions return through
    // each cache before ordinary node completions reach the scheduler.
    std::vector<int> completed;
    auto step_cache = [&](L2Cache& cache) {
        auto local = cache.step(current_cycle);
        cache.deliver_fills(local, current_cycle);
        completed.insert(completed.end(), local.begin(), local.end());
    };
    step_cache(*l2);
    // Rotate admission order when finite LLC ingress capacity is contested.
    for (size_t i = 0; i < local_caches.size(); ++i) {
        auto index = l2->fabric ? (i + current_cycle) % local_caches.size() : i;
        step_cache(*local_caches[index]);
    }
    for (auto& cache : kvd_caches) step_cache(*cache);
    for (int node_id : completed) {
        if (node_id_to_sp && node_id >= 0 &&
            node_id < static_cast<int>(node_id_to_sp->size())) {
            if (auto* sp = (*node_id_to_sp)[node_id]) {
                auto* cu = sms.at(node_id_to_sm->at(node_id));
                auto* node = sp->sp_scheduler->node_dict.at(node_id);
                if (cu->copy_destination != CopyDestination::EndToEnd &&
                    node->op_type == OpType::CP_DRAM2SRAM_TMA) {
                    // Stage the logical tile once after its final cache transaction returns.
                    if (--node->pending_transactions == 0) {
                        sp->emit(node, NodeEvent::OperandsRead, current_cycle);
                        node->pending_transactions = 1;
                        cu->copy_writes.push_back(node);
                    }
                    continue;
                }
                bool finished = sp->handle_memory_completion(node_id, current_cycle);
                if (finished && node_id_to_sm &&
                    node_id < static_cast<int>(node_id_to_sm->size())) {
                    int sm_id = (*node_id_to_sm)[node_id];
                    if (sm_id >= 0 && sm_id < static_cast<int>(sms.size())) {
                        sms[sm_id]->on_node_complete(node_id);
                    }
                }
            }
        }
    }

    // Step 2: Retry forward->SRAM failures (destination SRAM backpressure).
    if (noc) {
        size_t forward_retry_count = forward_to_sram_retry_queue.size();
        while (forward_retry_count-- > 0) {
            NoCForwardRetryEntry retry = forward_to_sram_retry_queue.front();
            forward_to_sram_retry_queue.pop_front();
            if (!enqueue_forward_to_destination_sram(
                    retry.req, current_cycle, sms,
                    pending_remote_reads, pending_remote_writes)) {
                forward_to_sram_retry_queue.push_back(retry);
            }
        }
    }

    // Step 3: Step NoC and handle completed NoC requests
    if (noc) {
        auto noc_completed = noc->step(current_cycle);
        for (const auto& req : noc_completed) {
            if (req.phase == NoCPhase::FORWARD) {
                // Forward complete: enqueue to target SM's SRAM.
                // If SRAM is full, keep request and retry next cycle.
                if (!enqueue_forward_to_destination_sram(
                        req, current_cycle, sms,
                        pending_remote_reads, pending_remote_writes)) {
                    forward_to_sram_retry_queue.push_back({req});
                }
            } else {
                // RETURN complete: read data arrived back at source SM
                route_completion_to_origin(req.node_id, req.src_sm_id,
                                           current_cycle, node_id_to_sp, sms);
            }
        }

        // Retry return-hop enqueue after NoC step so freed queue slots are
        // visible before new forward traffic is injected by SM pipelines.
        size_t return_retry_count = return_retry_queue.size();
        while (return_retry_count-- > 0) {
            NoCReturnRetryEntry retry = return_retry_queue.front();
            return_retry_queue.pop_front();
            const auto& entry = retry.entry;
            if (!noc->enqueue_return(entry.node_id, entry.src_sm_id,
                                     entry.dst_sm_id, entry.bytes,
                                     entry.bank_conflict, current_cycle)) {
                return_retry_queue.push_back(retry);
            }
        }
    }

    // Step 4: Step each SM
    // If NoC is enabled, collect unhandled SRAM completions (remote accesses)
    if (noc) {
        for (auto* sm_inst : sms) {
            std::vector<int> unhandled;
            sm_inst->step(current_cycle, cache_by_cu[sm_inst->sm_id], &unhandled);

            for (int node_id : unhandled) {
                // Check pending_remote_reads: need NoC return hop
                auto read_range = pending_remote_reads.equal_range(node_id);
                auto read_it = read_range.first;
                if (read_it != pending_remote_reads.end()) {
                    const auto& entry = read_it->second;
                    // Enqueue return: data travels from dst_sm back to src_sm
                    if (!noc->enqueue_return(entry.node_id, entry.src_sm_id,
                                             entry.dst_sm_id, entry.bytes,
                                             entry.bank_conflict, current_cycle)) {
                        return_retry_queue.push_back({entry});
                    }
                    pending_remote_reads.erase(read_it);
                    continue;
                }

                // Check pending_remote_writes: route directly to origin
                auto write_range = pending_remote_writes.equal_range(node_id);
                auto write_it = write_range.first;
                if (write_it != pending_remote_writes.end()) {
                    const auto& entry = write_it->second;
                    route_completion_to_origin(entry.node_id, entry.src_sm_id,
                                               current_cycle, node_id_to_sp, sms);
                    pending_remote_writes.erase(write_it);
                }
            }
        }
    } else {
        // No NoC: original path
        for (auto* sm_inst : sms) {
            sm_inst->step(current_cycle, cache_by_cu[sm_inst->sm_id]);
        }
    }
    dispatch_blocks(current_cycle);
}

} // namespace GTSim
