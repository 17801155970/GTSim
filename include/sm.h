#ifndef SM_H
#define SM_H

#include "subpartition.h"
#include "architecture.h"
#include "memory.h"
#include "tma.h"
#include "tmem.h"
#include <algorithm>
#include <vector>
#include <set>
#include <queue>
#include <deque>
#include <unordered_map>

namespace GTSim {

// Streaming Multiprocessor containing 4 subpartitions and shared memory
class SM {
public:
    int sm_id;
    std::vector<Subpartition*> sps;  // 4 subpartitions
    std::vector<Scheduler*> sp_schedulers;
    CopyDestination copy_destination;
    std::unique_ptr<Memory> dedicated_copy_port;
    std::deque<DAGNode*> copy_writes;
    Memory* sram;                     // Shared memory
    Memory* tmem_mem;                 // Tensor memory access model
    TMAUnit* tma;                     // TMA unit
    TMEMUnit* tmem;                   // Tensor Memory unit
    std::vector<Subpartition*>* node_id_to_sp;

    BlockResources capacity, used;
    std::map<int, BlockResources> requirements;
    struct ResidencyEvent {
        int cycle, block, resident_blocks;
        bool admitted;
        BlockResources used;
    };
    bool track_residency = false;
    std::vector<ResidencyEvent> residency;
    bool admit(int tb, int cycle = 0);
    bool fits(int tb) const;
    bool fits(const BlockResources& need) const;
    bool dynamic_blocks = false;
    int max_concurrent_blocks;  // Maximum concurrent thread blocks per SM

    // Thread block residency scheduling
    int max_resident_tbs;                          // R: maximum resident TBs (e.g., 2)
    std::set<int> resident_tb_ids;                 // Currently resident TB IDs
    std::queue<int> waiting_tb_queue;              // TBs waiting to be dispatched
    std::deque<int> tb_dispatch_ready;             // Ready cycles for dispatching waiting TBs
    std::set<int> all_tb_ids;                      // All unique TB IDs in workload
    std::unordered_map<int, std::vector<DAGNode*>> tb_to_nodes;  // Map TB ID to its nodes
    std::unordered_map<int, int> tb_remaining_count;  // Remaining nodes per TB (for fast completion check)
    std::unordered_map<int,int> node_id_to_tb_id;             // Direct mapping: node ID → TB ID (O(1) lookup)
    int block_schedule_latency_cycles;            // Delay before scheduling next TB after completion

    SM(int id, int warp_count, int tensor_throughput, int simd_throughput,
       int sfu_throughput, int ls_throughput_bytes,
       int tensor_latency_cycles, int simd_latency_cycles,
       int sfu_latency_cycles, int shfl_latency_cycles, int ls_latency_cycles,
       int tensor_width, int simd_width, int sfu_width, int ls_width_bytes,
       int sram_latency_cycles, int sram_bandwidth_bytes_per_cycle, int sram_queue_depth,
       bool o2, SchedulePolicy policy, int max_blocks,
       int l2_max_transactions_per_cycle_per_sp,
       int tma_setup_latency_cycles,
       int tma_issue_interval_cycles,
       int tma_issue_rate_bytes_per_cycle,
       int tmem_cols_per_cta,
       int tmem_issue_interval_cycles,
       int tmem_read_latency_cycles,
       int tmem_read_bandwidth_bytes_per_cycle,
       int tmem_write_latency_cycles,
       int tmem_write_bandwidth_bytes_per_cycle,
       int tmem_queue_depth,
       int startup_delay_cycles,
       int block_schedule_latency_cycles, const Architecture& architecture)
        : sm_id(id), max_concurrent_blocks(max_blocks), max_resident_tbs(max_blocks),
          block_schedule_latency_cycles(block_schedule_latency_cycles) {

        capacity = architecture.capacity;
        dynamic_blocks = architecture.dynamic_blocks;
        copy_destination = architecture.async_load_destination;
        if (copy_destination == CopyDestination::DedicatedWritePort)
            dedicated_copy_port = std::make_unique<Memory>(sram_latency_cycles,
                architecture.dedicated_write_bytes_per_cycle, sram_queue_depth);
        for (int i = 0; i < architecture.schedulers_per_cu; ++i) {
            sps.push_back(new Subpartition(i, warp_count, tensor_throughput, simd_throughput,
                                           sfu_throughput, ls_throughput_bytes,
                                           tensor_latency_cycles, simd_latency_cycles,
                                           sfu_latency_cycles, shfl_latency_cycles, ls_latency_cycles,
                                           tensor_width, simd_width, sfu_width, ls_width_bytes,
                                           o2, policy, l2_max_transactions_per_cycle_per_sp));
        }

        for (auto* sp : sps) {
            for (const auto& [name, p] : architecture.pipelines)
                sp->pipelines.push_back(new Pipeline(name, p.tail_latency_cycles,
                                                      p.elements_per_batch, p.elements_per_cycle));
            for (auto* pipe : sp->pipelines) {
                pipe->instance_base = sp->subpartition_id;
                pipe->work_rate = architecture.work_rate_pipelines.count(pipe->pipeline_name) != 0;
            }
        }
        for (const auto& [kind, count] : architecture.fu_instances) {
            auto pool = std::make_shared<FUIssuePool>(count);
            for (auto* sp : sps) {
                if (kind == "CopyCommand") sp->sp_scheduler->copy_entries = pool;
                for (auto* pipe : sp->pipelines) {
                    if (pipe->pipeline_name != kind) continue;
                    pipe->instances = pool;
                    pipe->instance_base = 0;
                }
            }
        }
        for (auto* sp : sps) {
            sp_schedulers.push_back(sp->sp_scheduler);
            sp->tmem_write_extra_latency_cycles =
                std::max(0, tmem_write_latency_cycles - tmem_read_latency_cycles);
        }
        for (auto* sp : sps) {
            sp->sp_scheduler->set_peer_schedulers(&sp_schedulers);
        }

        // CU-wide read/write queues, with the architecture's shared or independent budget.
        sram = new Memory(sram_latency_cycles, sram_bandwidth_bytes_per_cycle, sram_queue_depth);
        sram->requests_per_cycle = architecture.shared_requests_per_cycle;
        sram->shared_duplex_budget = architecture.shared_duplex_budget;
        if (dedicated_copy_port) dedicated_copy_port->requests_per_cycle = architecture.shared_requests_per_cycle;
        tmem_mem = new Memory(tmem_read_latency_cycles, tmem_read_bandwidth_bytes_per_cycle,
                              tmem_queue_depth);
        tmem_mem->memory_write_bandwidth = tmem_write_bandwidth_bytes_per_cycle;
        tmem_mem->memory_write_queue_depth = tmem_queue_depth;
        tmem_mem->memory_write_occupied_until = 0;
        tmem_mem->memory_latency = tmem_read_latency_cycles;
        // Memory class has shared latency field for read/write; use write enqueue
        // bank_conflict_factor to model additional write-side latency delta.
        tma = new TMAUnit(tma_setup_latency_cycles, tma_issue_interval_cycles,
                          tma_issue_rate_bytes_per_cycle);
        tmem = new TMEMUnit(tmem_cols_per_cta, tmem_issue_interval_cycles);
        for (auto* sp : sps) {
            sp->sp_scheduler->set_tma_unit(tma);
            sp->sp_scheduler->set_tmem_unit(tmem);
            sp->sp_scheduler->startup_delay_cycles = startup_delay_cycles;
        }
        node_id_to_sp = nullptr;
    }

    ~SM() {
        for (auto* sp : sps) delete sp;
        delete sram;
        delete tmem_mem;
        delete tma;
        delete tmem;
    }

    // Initialize thread block scheduler with all nodes assigned to this SM
    void initialize_tb_scheduler(const std::vector<DAGNode*>& all_nodes);

    // Check if a thread block has completed (all its nodes finished)
    bool is_tb_complete(int tb_id);

    // Dispatch the next waiting TB from the queue
    bool dispatch_next_tb(int current_cycle);

    // Check if a TB is currently resident
    bool is_tb_resident(int tb_id) const {
        return resident_tb_ids.find(tb_id) != resident_tb_ids.end();
    }

    // Step function for SM
    // If unhandled_sram_completions is non-null, SRAM completions for nodes
    // not owned by this SM's subpartitions are appended there (for NoC routing).
    void step(int current_cycle, L2Cache* l2,
              std::vector<int>* unhandled_sram_completions = nullptr);

    void on_node_complete(int node_id);

    void set_node_to_sp_map(std::vector<Subpartition*>* map) {
        node_id_to_sp = map;
    }

    // Set NoC pointer on all subpartitions
    void set_noc(class NoC* noc_ptr);
};

} // namespace GTSim

#endif // SM_H
