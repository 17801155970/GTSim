#ifndef SCHEDULER_H
#define SCHEDULER_H

#include "dag_node.h"
#include "pipeline.h"
#include "memory.h"
#include "tma.h"
#include "tmem.h"
#include <vector>
#include <deque>
#include <cstdint>
#include <unordered_map>
#include <optional>
#include <set>
#include <array>
#include <algorithm>

namespace GTSim {

// Forward declarations
class Memory;

enum class SchedulePolicy {
    GTO,
    RR,
    Component
};

// Scheduler implementing per-subpartition GTO (Greedy-Then-Oldest) policy
class Scheduler {
public:
    std::map<std::pair<int,int>, int> warp_slots; // (block, logical warp) -> local index
    std::shared_ptr<FUIssuePool> copy_entries;
    int dispatch_cycle = -1; // includes this scheduler participating in collective issue
    int scheduler_warp_num;
    std::vector<int> free_slots;
    std::vector<std::uint8_t>* scoreboard;              // Track completed nodes (global)
    std::vector<std::deque<DAGNode*>> ready_warp;       // Ready nodes per warp
    std::unordered_map<int, DAGNode*> node_dict;        // Quick node lookup

    // Track last issued pipeline per warp for fairness (O2 feature)
    std::vector<std::optional<std::string>> last_issued_pipeline;

    // Track last issue cycle for each warp (for GTO scheduling)
    std::vector<int> last_issue_cycle;

    // Track which warp issued last cycle
    int last_issued_warp;

    // Track which subpartition this scheduler belongs to
    int subpartition_id;

    // Configuration flags
    bool O2_enabled;  // Dynamic allocation
    SchedulePolicy schedule_policy;
    int rr_cursor;

    // TB residency optimization: O(1) lookup with event-driven updates
    std::vector<bool> warp_is_resident;                      // Per-warp residency flag
    std::unordered_map<int, std::map<int,std::vector<DAGNode*>>> block_nodes;
    std::vector<int> resident_warps;                          // Event-maintained scheduler candidates

    // Pipeline lookup optimization: O(1) hash map instead of O(N) linear search
    std::unordered_map<std::string, Pipeline*> pipeline_map;
    std::vector<Scheduler*>* peer_schedulers;
    std::vector<Pipeline*>* pipelines_ptr;
    TMAUnit* tma_unit;
    TMEMUnit* tmem_unit;
    std::vector<int> tma_next_issue_cycle;

    int sram_next_issue_cycle;
    static constexpr int kMemoryOpTypes = 11;
    std::array<std::vector<int>, kMemoryOpTypes> memory_next_issue_cycle;
    int startup_delay_cycles;

    Scheduler(int /*warp_count*/, bool o2 = false, SchedulePolicy policy = SchedulePolicy::GTO)
        : scheduler_warp_num(0), scoreboard(nullptr), last_issued_warp(-1), subpartition_id(-1),
          O2_enabled(o2), schedule_policy(policy), rr_cursor(0), peer_schedulers(nullptr),
          pipelines_ptr(nullptr), tma_unit(nullptr), tmem_unit(nullptr), sram_next_issue_cycle(0),
          startup_delay_cycles(0) {}

    void init_with_nodes(const std::vector<DAGNode*>& nodes, int, int sp_id,
                         std::vector<std::uint8_t>* global_scoreboard) {
        scoreboard = global_scoreboard;
        subpartition_id = sp_id;
        for (auto* n : nodes) {
            n->scheduler_slot = -1;
            node_dict.emplace(n->id, n);
            block_nodes[n->thread_block_id][n->warp_id].push_back(n);
        }
    }

    void on_tb_dispatch(int tb) {
        auto block = block_nodes.find(tb);
        if (block == block_nodes.end()) return;
        for (auto& [warp, nodes] : block->second) {
            int slot;
            if (free_slots.empty()) {
                slot = scheduler_warp_num++;
                ready_warp.emplace_back();
                last_issue_cycle.push_back(-1000);
                last_issued_pipeline.emplace_back();
                tma_next_issue_cycle.push_back(0);
                warp_is_resident.push_back(false);
                for (auto& throttle : memory_next_issue_cycle) throttle.push_back(0);
            } else {
                slot = free_slots.back();
                free_slots.pop_back();
            }
            warp_slots.emplace(std::make_pair(tb, warp), slot);
            resident_warps.push_back(slot);
            warp_is_resident[slot] = true;
            for (auto* n : nodes) {
                n->scheduler_slot = slot;
                enqueue_ready(n);
            }
        }
    }

    void on_tb_retire(int tb) {
        auto block = block_nodes.find(tb);
        if (block == block_nodes.end()) return;
        for (auto& [warp, nodes] : block->second) {
            int slot = warp_slots.at({tb,warp});
            for (auto* n : nodes) n->scheduler_slot = -1;
            warp_slots.erase({tb,warp});
            resident_warps.erase(std::find(resident_warps.begin(), resident_warps.end(), slot));
            ready_warp[slot].clear();
            warp_is_resident[slot] = false;
            last_issue_cycle[slot] = -1000;
            if (last_issued_warp == slot) last_issued_warp = -1;
            last_issued_pipeline[slot].reset();
            tma_next_issue_cycle[slot] = 0;
            for (auto& throttle : memory_next_issue_cycle) throttle[slot] = 0;
            free_slots.push_back(slot);
        }
        block_nodes.erase(block);
    }

    // Main scheduling function - returns list of issued nodes
    std::vector<DAGNode*> schedule(int current_cycle, std::vector<Pipeline*>& pipelines,
                                   Memory* sram, L2Cache* l2);

    void enqueue_ready(DAGNode* node) {
        if (node->scheduler_slot < 0 || node->finished || node->remaining_deps != 0) return;
        if (schedule_policy == SchedulePolicy::Component) component_ready.push_back(node);
        else ready_warp[node->scheduler_slot].push_back(node);
    }

    void throttle_sram_issue(int next_cycle) {
        if (next_cycle > sram_next_issue_cycle) {
            sram_next_issue_cycle = next_cycle;
        }
    }

    void throttle_memory_issue(int op_index, int warp_id, int next_cycle) {
        if (op_index < 0 || op_index >= kMemoryOpTypes) {
            return;
        }
        auto& cycles = memory_next_issue_cycle[op_index];
        if (warp_id < 0 || warp_id >= static_cast<int>(cycles.size())) {
            return;
        }
        if (next_cycle > cycles[warp_id]) {
            cycles[warp_id] = next_cycle;
        }
    }

    void set_peer_schedulers(std::vector<Scheduler*>* peers) {
        peer_schedulers = peers;
    }

    void set_pipelines(std::vector<Pipeline*>* pipes) {
        pipelines_ptr = pipes;
    }

    void set_tma_unit(TMAUnit* unit) {
        tma_unit = unit;
    }

    void set_tmem_unit(TMEMUnit* unit) {
        tmem_unit = unit;
    }

    bool tma_ready(const DAGNode* node, int current_cycle) const {
        if (node->scheduler_slot < 0 || node->scheduler_slot >= static_cast<int>(tma_next_issue_cycle.size())) {
            return false;
        }
        if (copy_entries) return copy_entries->available(current_cycle) >= 0;
        return current_cycle >= tma_next_issue_cycle[node->scheduler_slot];
    }

    void ensure_pipeline_map() {
        if (!pipeline_map.empty() || pipelines_ptr == nullptr) {
            return;
        }
        for (auto* pipe : *pipelines_ptr) {
            pipeline_map[pipe->pipeline_name] = pipe;
        }
    }

private:
    std::deque<DAGNode*> component_ready;
    std::vector<DAGNode*> dispatch_components(int cycle, std::vector<Pipeline*>& pipelines,
                                              Memory* sram, L2Cache* l2);
    std::vector<DAGNode*> try_issue_collective(DAGNode* leader, int cycle,
            std::vector<Pipeline*>& pipelines, Memory* sram, L2Cache* l2);
    // Helper: Check if node is ready and find its pipeline
    Pipeline* node_ready_and_pipe(DAGNode* node, int current_cycle,
                                  std::vector<Pipeline*>& pipelines,
                                  Memory* sram, L2Cache* l2);

    // Helper: Try to issue one instruction from given warp
    std::pair<DAGNode*, Pipeline*> try_issue_from_warp(
        int warp_id, int current_cycle, std::vector<Pipeline*>& pipelines,
        Memory* sram, L2Cache* l2);

    // Helper: Issue a node and update tracking state
    void issue_node(DAGNode* node, Pipeline* pipe, int current_cycle,
                   Memory* sram, L2Cache* l2, int issue_span_override = -1, int instance = -1);
};

} // namespace GTSim

#endif // SCHEDULER_H
