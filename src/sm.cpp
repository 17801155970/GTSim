#include "sm.h"
#include "noc.h"
#include <algorithm>

namespace GTSim {

bool SM::fits(int tb) const {
    return fits(requirements.at(tb));
}

bool SM::fits(const BlockResources& need) const {
    if (static_cast<int>(resident_tb_ids.size()) >= max_resident_tbs ||
        need.warps > capacity.warps - used.warps ||
        need.register_bytes > capacity.register_bytes - used.register_bytes ||
        need.shared_bytes > capacity.shared_bytes - used.shared_bytes) return false;
    return true;
}

bool SM::admit(int tb, int cycle) {
    if (!fits(tb)) return false;
    const auto& need = requirements.at(tb);
    used.warps += need.warps;
    used.register_bytes += need.register_bytes;
    used.shared_bytes += need.shared_bytes;
    resident_tb_ids.insert(tb);
    if (track_residency) residency.push_back({cycle, tb, static_cast<int>(resident_tb_ids.size()), true, used});
    for (auto* sp : sps) sp->sp_scheduler->on_tb_dispatch(tb);
    return true;
}

void SM::initialize_tb_scheduler(const std::vector<DAGNode*>& all_nodes) {
    // Build mapping from TB ID to nodes
    for (auto* node : all_nodes) {
        int tb_id = node->thread_block_id;
        all_tb_ids.insert(tb_id);
        tb_to_nodes[tb_id].push_back(node);
        node_id_to_tb_id.emplace(node->id, tb_id);
    }

    // Initialize remaining node counters for fast completion checks
    for (int tb_id : all_tb_ids) {
        tb_remaining_count[tb_id] = static_cast<int>(tb_to_nodes[tb_id].size());
    }

    // Dispatch first R TBs as resident
    for (int tb : all_tb_ids) {
        if (dynamic_blocks || !admit(tb)) waiting_tb_queue.push(tb);
    }
    tb_dispatch_ready.clear();
}

bool SM::is_tb_complete(int tb_id) {
    // Optimized: O(1) counter check instead of O(nodes) iteration
    auto it = tb_remaining_count.find(tb_id);
    if (it == tb_remaining_count.end()) {
        return true;  // No nodes for this TB
    }
    return it->second == 0;
}

bool SM::dispatch_next_tb(int current_cycle) {
    if (waiting_tb_queue.empty()) {
        return false;  // No TBs waiting
    }

    if (!tb_dispatch_ready.empty() && current_cycle < tb_dispatch_ready.front()) {
        return false;  // Dispatch delay not yet satisfied
    }

    if (!admit(waiting_tb_queue.front(), current_cycle)) return false;
    waiting_tb_queue.pop();
    if (!tb_dispatch_ready.empty()) tb_dispatch_ready.pop_front();
    return true;
}

void SM::on_node_complete(int node_id) {
    auto owner = node_id_to_tb_id.find(node_id);
    if (owner == node_id_to_tb_id.end()) return;
    int tb_id = owner->second;
    auto it = tb_remaining_count.find(tb_id);
    if (it != tb_remaining_count.end() && it->second > 0) {
        it->second--;
    }
}

void SM::set_noc(NoC* noc_ptr) {
    for (auto* sp : sps) {
        sp->noc = noc_ptr;
        sp->owning_sm_id = sm_id;
    }
}

void SM::step(int current_cycle, L2Cache* l2,
              std::vector<int>* unhandled_sram_completions) {
    // Step 1: Step SRAM and handle completions
    auto completed = sram->step(current_cycle);
    Memory* copy_port = sram;
    if (dedicated_copy_port) {
        auto writes = dedicated_copy_port->step(current_cycle);
        completed.insert(completed.end(), writes.begin(), writes.end());
        copy_port = dedicated_copy_port.get();
    }
    while (!copy_writes.empty()) {
        auto* tile = copy_writes.front();
        int bytes = tile->tile.element_count() * tile->element_size_bytes();
        if (!copy_port->enqueue(tile->id, bytes, current_cycle, 0, true)) break;
        copy_writes.pop_front();
    }
    for (int node_id : completed) {
        if (node_id_to_sp && node_id >= 0 &&
            node_id < static_cast<int>(node_id_to_sp->size())) {
            if (auto* sp = (*node_id_to_sp)[node_id]) {
                if (std::find(sps.begin(), sps.end(), sp) != sps.end()) {
                    bool finished = sp->handle_memory_completion(node_id, current_cycle);
                    if (finished) {
                        on_node_complete(node_id);
                    }
                } else if (unhandled_sram_completions) {
                    // This SRAM completion is for a node owned by another SM's subpartition
                    // (remote access that was enqueued on this SM's SRAM by the NoC)
                    unhandled_sram_completions->push_back(node_id);
                }
            }
        }
    }

    // Step 2: Step TMEM memory and handle completions
    auto tmem_completed = tmem_mem->step(current_cycle);
    for (int node_id : tmem_completed) {
        if (node_id_to_sp && node_id >= 0 &&
            node_id < static_cast<int>(node_id_to_sp->size())) {
            if (auto* sp = (*node_id_to_sp)[node_id]) {
                if (std::find(sps.begin(), sps.end(), sp) != sps.end()) {
                    bool finished = sp->handle_memory_completion(node_id, current_cycle);
                    if (finished) {
                        on_node_complete(node_id);
                    }
                }
            }
        }
    }

    // Step 3: Step TMA unit (enqueues L2 transactions)
    auto tma_issued = tma->step(current_cycle);
    if (!tma_issued.empty()) {
        for (int node_id : tma_issued) {
            if (node_id_to_sp && node_id >= 0 &&
                node_id < static_cast<int>(node_id_to_sp->size())) {
                if (auto* sp = (*node_id_to_sp)[node_id]) {
                    if (std::find(sps.begin(), sps.end(), sp) != sps.end()) {
                        sp->handle_tma_issue_complete(node_id, current_cycle);
                    }
                }
            }
        }
    }

    // Step 4: Step each subpartition
    for (auto* sp : sps) {
        auto non_memory_completions = sp->step(current_cycle, sram, tmem_mem, l2);

        // Decrement TB remaining count using direct array lookup (O(1))
        for (int node_id : non_memory_completions) {
            on_node_complete(node_id);
        }

        // Global scoreboard already updated at completion time.
    }

    // Step 5: Check for completed TBs and dispatch new ones
    std::vector<int> completed_tbs;
    for (int tb_id : resident_tb_ids) {
        if (is_tb_complete(tb_id)) {
            completed_tbs.push_back(tb_id);
        }
    }

    for (int tb_id : completed_tbs) {
        // Notify all subpartitions about TB retire (event-driven)
        for (auto* sp : sps) {
            sp->sp_scheduler->on_tb_retire(tb_id);
        }

        resident_tb_ids.erase(tb_id);
        const auto& need = requirements.at(tb_id);
        used.warps -= need.warps;
        used.register_bytes -= need.register_bytes;
        used.shared_bytes -= need.shared_bytes;
        if (track_residency)
            residency.push_back({current_cycle, tb_id, static_cast<int>(resident_tb_ids.size()), false, used});
        if (block_schedule_latency_cycles > 0) {
            tb_dispatch_ready.push_back(current_cycle + block_schedule_latency_cycles);
        } else {
            tb_dispatch_ready.push_back(current_cycle);
        }
    }

    while (resident_tb_ids.size() < static_cast<size_t>(max_resident_tbs) &&
           !waiting_tb_queue.empty()) {
        if (!dispatch_next_tb(current_cycle)) {
            break;
        }
    }
}

} // namespace GTSim
