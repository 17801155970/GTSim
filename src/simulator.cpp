#include "simulator.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iomanip>
#include <limits>

namespace GTSim {

void Simulator::print_configuration(bool verbose) {
    if (!verbose) return;

    *output_stream << "Starting simulation with " << dag->nodes.size() << " nodes...\n";

    if (!config.profile_path.empty())
        *output_stream << "Profile: " << config.profile_path << "\nStatus: " << config.profile_status << "\n";
    // Show warp distribution
    std::unordered_map<int, int> warp_distribution;
    for (auto* node : dag->nodes) {
        warp_distribution[node->warp_id]++;
    }

    *output_stream << "Warp distribution: ";
    for (const auto& [warp_id, count] : warp_distribution) {
        *output_stream << warp_id << ":" << count << " ";
    }
    *output_stream << "\n";
    std::int64_t launched_warps = 0;
    for (const auto& block : dag->block_resources) launched_warps += block.second.warps;
    *output_stream << "Launched warps across all blocks: " << launched_warps << "\n";
    *output_stream << "Device: " << config.architecture.name;
    *output_stream << ", block placement: " << (config.architecture.dynamic_blocks ? "dynamic" : "fixed");
    if (config.schedule_policy == SchedulePolicy::Component)
        *output_stream << ", execution: CU component queues\n";
    else
        *output_stream << ", schedulers/CU: " << config.architecture.schedulers_per_cu << "\n";
    for (const auto& [name, count] : config.architecture.fu_instances)
        *output_stream << name << " instances/CU: " << count << "\n";
    if (const auto* port = simulated_gpu->l2->fabric.get())
        *output_stream << "LLC/Fabric policy: ce_equal direction=equal_ready queue=oldest_ready"
                       << " unit=bytes_per_core_cycle scope=device_shared total=" << port->total
                       << " ce_read=" << port->read_cap << " ce_write=" << port->write_cap
                       << " global_write=" << port->global_write_cap << " propagation=" << port->latency
                       << " source=" << config.architecture.fabric_source << "\n";
    for (const auto& entry : config.architecture.instructions) {
        const auto& name = entry.first;
        const auto model = config.architecture.instruction_model(name);
        if (model.issue_interval > 0 || model.result_latency >= 0) {
            *output_stream << name << " on " << model.pipeline << ": II=" << model.issue_interval
                           << " cycles/batch, L=" << model.result_latency << " cycles from issue";
            if (!model.cost_source.empty())
                *output_stream << ", operand-read=" << model.read_latency << ", source=" << model.cost_source;
            *output_stream << "\n";
        }
        if (model.service_elements_per_cycle > 0)
            *output_stream << name << " on " << model.pipeline << ": "
                           << model.service_elements_per_cycle << " elements/core cycle/CU\n";
    }
    if (config.workload_type == WorkloadType::PPU_GEMM || config.workload_type == WorkloadType::PPU_DEVICE_IR) {
        const auto& kvd = config.architecture.kvd_cache;
        *output_stream << "Active CUs: " << config.num_sms
                       << ", CUs per CE cache: " << config.architecture.local_cache.cus_per_cache
                       << ", TSM bytes/CU: " << config.architecture.capacity.shared_bytes
                       << ", max blocks/CU: " << config.max_concurrent_blocks_per_sm << "\n";
        *output_stream << "Core frequency: " << config.core_frequency_mhz << " MHz"
                       << ", register bytes/CU: " << config.architecture.capacity.register_bytes << "\n"
                       << "HBM: " << config.dram_size_bytes << " bytes, " << config.dram_bandwidth_gbps << " GB/s\n"
                       << "LLC: " << config.l2_cache_size_bytes << " bytes, "
                       << config.l2_bandwidth_bytes_per_cycle << " bytes/core cycle\n"
                       << "L2 per CE: " << config.architecture.local_cache.capacity_bytes << " bytes, "
                       << config.architecture.local_cache.read_write_bytes_per_cycle << " bytes/core cycle\n"
                       << "L2 fabric read per CE: "
                       << config.architecture.local_cache.fabric_read_bytes_per_cycle << " bytes/core cycle (0 = unlimited)\n"
                       << "SIMD width: " << config.simd_width << " elements/core cycle/CU\n"
                       << "SFU width: " << config.sfu_width << " elements/core cycle/CU\n";
        *output_stream << "TSM requests per cycle per read/write port: "
                       << config.architecture.shared_requests_per_cycle << " (0 = byte bandwidth only)\n";
        *output_stream << "TSM port mode: " << (config.architecture.shared_duplex_budget ? "shared" : "independent")
                       << ", bytes/cycle: " << config.sram_bandwidth_bytes_per_cycle
                       << ", enqueue-to-service fixed latency: " << config.sram_latency_cycles << "\n"
                       << "LD/ST frontend: batch=" << config.ls_throughput_bytes << " bytes, width=" << config.ls_width_bytes
                       << " bytes/cycle, tail=" << config.ls_latency_cycles << " cycles (before TSM enqueue)\n";
        if (kvd.cus_per_cache > 0)
            *output_stream << "KVD: " << kvd.capacity_bytes << " bytes per instance, "
                           << kvd.cus_per_cache << " CU(s) per instance, "
                           << kvd.read_write_bytes_per_cycle << " bytes/core cycle, "
                           << kvd.latency_cycles << " cycle latency\n";
        else
            *output_stream << "KVD: disabled\n";
        return;
    }
    *output_stream << "Dynamic Allocation (O2): " << (config.O2_dynamic_allocation ? "ENABLED" : "DISABLED") << "\n";
    if (config.O2_dynamic_allocation) {
        *output_stream << "  O2 Behavior: Scan entire warp for ready nodes before switching warps\n";
        *output_stream << "  Pipeline fairness: Prefer different pipeline than last issued\n";
    }

    *output_stream << "Scheduling policy: " << (config.schedule_policy == SchedulePolicy::GTO ? "GTO" : "RR") << "\n";
    *output_stream << "Memory model: T_sum = T_frontend + T_queuing + T_data + T_bank_conflict\n";
    *output_stream << "Tensor throughput: " << config.tensor_core_throughput << " ops/inst\n";
    *output_stream << "SIMD throughput: " << config.simd_throughput << " ops/inst\n";
    *output_stream << "SFU throughput: " << config.sfu_throughput << " ops/inst\n";
    *output_stream << "LS throughput: " << config.ls_throughput_bytes << " bytes/inst\n";
    *output_stream << "Tensor width: " << config.tensor_core_width << " fragment elements/cycle/subpartition\n";
    *output_stream << "SIMD width: " << config.simd_width << " ops/cycle\n";
    *output_stream << "SFU width: " << config.sfu_width << " ops/cycle\n";
    *output_stream << "LS width: " << config.ls_width_bytes << " bytes/cycle\n";
    *output_stream << "Number of SMs: " << config.num_sms << "\n";
    if (config.cluster_size > 0) {
        *output_stream << "Cluster size: " << config.cluster_size << " SMs\n";
        *output_stream << "Cluster NoC bandwidth: "
                       << config.cluster_noc_bandwidth_bytes_per_cycle
                       << " bytes/cycle\n";
        *output_stream << "Cluster NoC latency: "
                       << config.cluster_noc_latency_cycles << " cycles\n";
    } else {
        *output_stream << "Cluster size: DISABLED\n";
    }
    *output_stream << "Max concurrent blocks per SM: " << config.max_concurrent_blocks_per_sm << "\n";
    const char* workload_name = "Unknown";
    switch (config.workload_type) {
        case WorkloadType::PPU_GEMM: workload_name = "PPU GEMM"; break;
        case WorkloadType::PPU_DEVICE_IR: workload_name = "PPU device IR"; break;
        case WorkloadType::GEMM: workload_name = "GEMM"; break;
        case WorkloadType::FA3: workload_name = "FA3"; break;
        case WorkloadType::FlashMLA: workload_name = "FlashMLA"; break;
        case WorkloadType::FlashDecoding: workload_name = "FlashDecoding"; break;
        case WorkloadType::ClusterReduce: workload_name = "ClusterReduce"; break;
    }
    *output_stream << "Workload type: " << workload_name << "\n";
    if (!simulated_gpu->sms.empty()) {
        *output_stream << "SRAM read queue depth: " << simulated_gpu->sms[0]->sram->memory_queue_depth << "\n";
        *output_stream << "SRAM write queue depth: " << simulated_gpu->sms[0]->sram->memory_write_queue_depth << "\n";
        *output_stream << "TMEM read queue depth: " << simulated_gpu->sms[0]->tmem_mem->memory_queue_depth << "\n";
        *output_stream << "TMEM write queue depth: " << simulated_gpu->sms[0]->tmem_mem->memory_write_queue_depth << "\n";
        *output_stream << "TMEM read latency: " << config.tmem_read_latency_cycles << " cycles\n";
        *output_stream << "TMEM write latency: " << config.tmem_write_latency_cycles << " cycles\n";
        *output_stream << "TMEM read bandwidth: " << config.tmem_read_bandwidth_bytes_per_cycle << " bytes/cycle\n";
        *output_stream << "TMEM write bandwidth: " << config.tmem_write_bandwidth_bytes_per_cycle << " bytes/cycle\n";
    }
    *output_stream << "L2 cache size: " << config.l2_cache_size_bytes << " bytes\n";
    *output_stream << "L2 line size: " << config.l2_line_size_bytes << " bytes\n";
    *output_stream << "L2 hit latency: " << config.l2_hit_latency_cycles << " cycles\n";
    *output_stream << "L2 miss penalty: " << config.l2_miss_penalty_cycles << " cycles\n";
    *output_stream << "L2 bandwidth: " << config.l2_bandwidth_bytes_per_cycle << " bytes/cycle\n";
    *output_stream << "L2 write bandwidth: " << config.l2_write_bandwidth_bytes_per_cycle
                   << " bytes/cycle\n";
    *output_stream << "L2 queue depth: " << config.l2_queue_depth << "\n";
    *output_stream << "L2 max transactions per cycle per subpartition: "
                   << config.l2_max_transactions_per_cycle_per_sp << "\n";
    *output_stream << "DRAM size: " << config.dram_size_bytes << " bytes\n";
    double dram_bytes_per_cycle = (config.dram_bandwidth_gbps * 1e9) /
                                  (config.dram_frequency_mhz * 1e6);
    *output_stream << "DRAM bandwidth: " << config.dram_bandwidth_gbps << " GB/s"
                   << " (" << std::fixed << std::setprecision(2)
                   << dram_bytes_per_cycle << " bytes/cycle)\n";
    *output_stream << "DRAM latency (miss penalty): " << config.l2_miss_penalty_cycles << " cycles\n";
    *output_stream << "Core frequency: " << config.core_frequency_mhz << " MHz\n";
    *output_stream << "DRAM frequency: " << config.dram_frequency_mhz << " MHz\n\n";
}

void Simulator::print_statistics(bool verbose) {
    if (!verbose) return;

    *output_stream << "\n✅ Simulation completed at cycle " << cycle << "\n\n";

    // Bank conflict statistics
    int total_conflicts = 0;
    int total_conflict_cycles = 0;
    for (auto* sm_inst : simulated_gpu->sms) {
        total_conflicts += sm_inst->sram->num_loads_with_conflicts;
        total_conflict_cycles += sm_inst->sram->total_bank_conflict_cycles;
    }

    *output_stream << "Shared Memory Bank Conflict Stats:\n";
    *output_stream << "  Total ld.sram2reg with conflicts: " << total_conflicts << "\n";
    *output_stream << "  Total cycles added by conflicts: " << total_conflict_cycles << "\n";
    if (total_conflicts > 0) {
        double avg_conflict = static_cast<double>(total_conflict_cycles) / total_conflicts;
        *output_stream << "  Average conflict cycles per conflicted load: "
                  << std::fixed << std::setprecision(2) << avg_conflict << "\n";
    }
    *output_stream << "\n";
}

bool Simulator::run(int max_cycles, bool verbose, RunWallTimes* wall_times) {
    using Clock = std::chrono::steady_clock;
    const auto begin = wall_times ? Clock::now() : Clock::time_point{};
    print_configuration(verbose);
    const auto loop_begin = wall_times ? Clock::now() : Clock::time_point{};

    if (cycle == 0 && !dag->nodes.empty() && config.startup_delay_cycles > 0) {
        cycle = std::max(0, config.startup_delay_cycles - 1);
    }

    while (cycle < max_cycles && (completed_node_count < dag->nodes.size() || simulated_gpu->fabric_pending())) {
        step();
        if (kernel_completion_cycle < 0 && completed_node_count == dag->nodes.size())
            kernel_completion_cycle = cycle;
        if (verbose && cycle % 10000 == 0) {
            *output_stream << "Progress: cycle " << cycle << "\n";
        }

    }

    const auto loop_end = wall_times ? Clock::now() : Clock::time_point{};
    auto record_wall = [&]() {
        if (wall_times) {
            wall_times->simulation_loop = std::chrono::duration<double>(loop_end - loop_begin).count();
            wall_times->console_output = std::chrono::duration<double>(loop_begin - begin + Clock::now() - loop_end).count();
        }
    };
    if (completed_node_count == dag->nodes.size() && !simulated_gpu->fabric_pending()) {
        print_statistics(verbose);
        print_results();
        record_wall();
        return true;
    }

    if (verbose) {
        *output_stream << "⚠️ Timeout at cycle " << cycle << "\n\n";
        print_results();
    }
    record_wall();
    return false;
}

void Simulator::print_results() {
    if (!config.silence_mode) {
        const int kLineWidth = 160;
        *output_stream << std::string(kLineWidth, '=') << "\n";
        *output_stream << std::left << std::setw(6) << "ID"
                  << std::setw(40) << "Name"
                  << std::setw(8) << "Type"
                  << std::setw(24) << "Op"
                  << std::setw(6) << "Warp"
                  << std::setw(6) << "SM"
                  << std::setw(6) << "TB"
                  << std::setw(8) << "Start"
                  << std::setw(8) << "End"
                  << std::setw(6) << "Dur" << "\n";
        *output_stream << std::string(kLineWidth, '=') << "\n";

        std::map<int,std::vector<DAGNode*>> by_warp;
        for (auto* node : dag->nodes) by_warp[node->warp_id].push_back(node);
        for (auto& [warp_id, warp_nodes] : by_warp) {
            std::sort(warp_nodes.begin(), warp_nodes.end(),
                      [](const DAGNode* a, const DAGNode* b) {
                          int a_issue = (a->issue_cycle >= 0) ? a->issue_cycle
                                                              : std::numeric_limits<int>::max();
                          int b_issue = (b->issue_cycle >= 0) ? b->issue_cycle
                                                              : std::numeric_limits<int>::max();
                          if (a_issue != b_issue) return a_issue < b_issue;
                          if (a->start != b->start) return a->start < b->start;
                          return a->id < b->id;
                      });

            *output_stream << "\n--- Warp " << warp_id << " (" << warp_nodes.size() << " nodes) ---\n";

            for (auto* node : warp_nodes) {
                int duration = (node->end != -1 && node->start != -1) ? (node->end - node->start) : -1;
                std::string status = node->finished ? "✓" : "✗";

                *output_stream << std::left << std::setw(6) << node->id
                          << std::setw(40) << node->name
                          << std::setw(8) << node->execution_pipeline
                          << std::setw(24) << node->op
                          << std::setw(6) << node->warp_id
                          << std::setw(6) << node->sm_id
                          << std::setw(6) << node->thread_block_id
                          << std::setw(8) << node->start
                          << std::setw(8) << node->end
                          << std::setw(6) << duration
                          << status << "\n";
            }
        }

        *output_stream << "\n" << std::string(kLineWidth, '=') << "\n";
    }
    int finished = 0;
    for (auto* node : dag->nodes) {
        if (node->finished) finished++;
    }

    int kernel_start = std::numeric_limits<int>::max();
    int last_tma_issue = std::numeric_limits<int>::min();
    int last_store_start = -1, last_store_transactions = -1;
    bool all_stores_started = true, all_store_transactions_issued = true;
    for (auto* node : dag->nodes) {
        if (node->start >= 0) {
            kernel_start = std::min(kernel_start, node->start);
        }
        if (node->op_type == OpType::CP_SRAM2DRAM_TMA &&
            node->tma_issue_complete_cycle >= 0) {
            last_tma_issue = std::max(last_tma_issue, node->tma_issue_complete_cycle);
        }
        if (node->op_type == OpType::CP_SRAM2DRAM_TMA || node->op_type == OpType::CP_SRAM2DRAM ||
            (node->op_type == OpType::ST_REG2DRAM && node->op != "ppu15.spill_store")) {
            int issued = node->event_cycles[static_cast<int>(NodeEvent::TransactionsIssued)];
            all_stores_started &= node->issue_cycle >= 0;
            all_store_transactions_issued &= issued >= 0;
            last_store_start = std::max(last_store_start, node->issue_cycle);
            last_store_transactions = std::max(last_store_transactions, issued);
        }
    }
    int total_cycles = cycle;
    std::string kernel_time_line;
    if (last_tma_issue != std::numeric_limits<int>::min()) {
        kernel_time_line = "Kernel time (last TMA issue cycle): " + std::to_string(last_tma_issue);
    }

    struct TBStats {
        int min_start;
        int max_end;
        int node_count;
        int finished_count;
        int first_sm_id;
        int first_wgmma_issue;
        int first_st_start;
        int last_st_end;
        int first_div_start;
        int last_div_end;
        int first_tma_store_start;
        int last_tma_store_end;
        TBStats()
            : min_start(std::numeric_limits<int>::max()),
              max_end(std::numeric_limits<int>::min()),
              node_count(0),
              finished_count(0),
              first_sm_id(-1),
              first_wgmma_issue(std::numeric_limits<int>::max()),
              first_st_start(std::numeric_limits<int>::max()),
              last_st_end(std::numeric_limits<int>::min()),
              first_div_start(std::numeric_limits<int>::max()),
              last_div_end(std::numeric_limits<int>::min()),
              first_tma_store_start(std::numeric_limits<int>::max()),
              last_tma_store_end(std::numeric_limits<int>::min()) {}
    };
    struct TileKey {
        int tb_id;
        int tile_id;
        bool operator==(const TileKey& other) const {
            return tb_id == other.tb_id && tile_id == other.tile_id;
        }
    };
    struct TileKeyHash {
        std::size_t operator()(const TileKey& key) const {
            std::size_t h1 = std::hash<int>{}(key.tb_id);
            std::size_t h2 = std::hash<int>{}(key.tile_id);
            return h1 ^ (h2 + 0x9e3779b9U + (h1 << 6) + (h1 >> 2));
        }
    };

    auto parse_tile_id = [](const std::string& name) -> int {
        std::size_t pos = name.find("_Tile");
        if (pos == std::string::npos) return -1;
        pos += 5;
        int tile_id = 0;
        bool has_digits = false;
        while (pos < name.size() &&
               std::isdigit(static_cast<unsigned char>(name[pos]))) {
            has_digits = true;
            tile_id = tile_id * 10 + (name[pos] - '0');
            ++pos;
        }
        return has_digits ? tile_id : -1;
    };

    std::unordered_map<TileKey, TBStats, TileKeyHash> tile_stats;
    struct RoundCpStats {
        int min_start;
        int max_end;
        RoundCpStats()
            : min_start(std::numeric_limits<int>::max()),
              max_end(std::numeric_limits<int>::min()) {}
    };
    struct RoundComputeStats {
        int min_load_start;
        int max_mma_end;
        RoundComputeStats()
            : min_load_start(std::numeric_limits<int>::max()),
              max_mma_end(std::numeric_limits<int>::min()) {}
    };
    std::unordered_map<TileKey, std::unordered_map<int, RoundCpStats>, TileKeyHash> tile_cp_rounds;
    std::unordered_map<TileKey, std::unordered_map<int, RoundComputeStats>, TileKeyHash> tile_compute_rounds;
    auto parse_outer_id = [](const std::string& name) -> int {
        std::size_t pos = name.find("_outer");
        if (pos == std::string::npos) {
            pos = name.find("_k");
            if (pos == std::string::npos) return -1;
            pos += 2;
        } else {
            pos += 6;
        }
        int outer_id = 0;
        bool has_digits = false;
        while (pos < name.size() &&
               std::isdigit(static_cast<unsigned char>(name[pos]))) {
            has_digits = true;
            outer_id = outer_id * 10 + (name[pos] - '0');
            ++pos;
        }
        return has_digits ? outer_id : -1;
    };
    if (config.workload_type == WorkloadType::GEMM) {
        for (auto* node : dag->nodes) {
            if (node->thread_block_id < 0) continue;
            int tile_id = parse_tile_id(node->name);
            if (tile_id < 0) {
                continue;
            }
            TileKey key{node->thread_block_id, tile_id};
            auto& stats = tile_stats[key];
            stats.node_count++;
            if (node->finished) stats.finished_count++;
            if (stats.first_sm_id < 0 && node->sm_id >= 0) {
                stats.first_sm_id = node->sm_id;
            }
            if (node->start >= 0) stats.min_start = std::min(stats.min_start, node->start);
            if (node->end >= 0) stats.max_end = std::max(stats.max_end, node->end);
            if (node->start >= 0) {
                if (node->op_type == OpType::WGMMA && node->issue_cycle >= 0) {
                    stats.first_wgmma_issue =
                        std::min(stats.first_wgmma_issue, node->issue_cycle);
                }
                if (node->op_type == OpType::ST_REG2SRAM) {
                    stats.first_st_start = std::min(stats.first_st_start, node->start);
                }
                if (node->op_type == OpType::CP_SRAM2DRAM_TMA) {
                    stats.first_tma_store_start =
                        std::min(stats.first_tma_store_start, node->start);
                }
            }
            if (node->end >= 0) {
                if (node->op_type == OpType::ST_REG2SRAM) {
                    stats.last_st_end = std::max(stats.last_st_end, node->end);
                }
                if (node->op_type == OpType::CP_SRAM2DRAM_TMA) {
                    stats.last_tma_store_end =
                        std::max(stats.last_tma_store_end, node->end);
                }
            }
            int outer_id = parse_outer_id(node->name);
            if (outer_id >= 0) {
                if (node->op_type == OpType::CP_DRAM2SRAM_TMA &&
                    node->start >= 0 && node->end >= 0) {
                    auto& round = tile_cp_rounds[key][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                }
                if (node->op_type == OpType::WGMMA &&
                    node->end >= 0) {
                    auto& round = tile_compute_rounds[key][outer_id];
                    round.min_load_start = std::min(round.min_load_start, node->start);
                    round.max_mma_end = std::max(round.max_mma_end, node->end);
                }
            }
        }
        if (!tile_stats.empty()) {
            *output_stream << "\nTile Stats:\n";
            *output_stream << std::left << std::setw(8) << "TB"
                      << std::setw(6) << "SM"
                      << std::setw(8) << "Tile"
                      << std::setw(10) << "Start"
                      << std::setw(10) << "End"
                      << std::setw(10) << "Latency"
                      << std::setw(12) << "PreSt"
                      << std::setw(10) << "St"
                      << std::setw(10) << "Store"
                      << std::setw(12) << "CpAvg"
                      << std::setw(12) << "Mma"
                      << std::setw(12) << "MmaStart"
                      << std::setw(12) << "Finished"
                      << std::setw(8) << "Nodes" << "\n";
            *output_stream << std::string(140, '-') << "\n";
            std::vector<TileKey> keys;
            keys.reserve(tile_stats.size());
            for (const auto& [key, _] : tile_stats) keys.push_back(key);
            std::sort(keys.begin(), keys.end(),
                      [](const TileKey& a, const TileKey& b) {
                          if (a.tb_id != b.tb_id) return a.tb_id < b.tb_id;
                          return a.tile_id < b.tile_id;
                      });
            for (const auto& key : keys) {
                const auto& stats = tile_stats[key];
                int latency = (stats.min_start != std::numeric_limits<int>::max() &&
                               stats.max_end != std::numeric_limits<int>::min())
                                  ? (stats.max_end - stats.min_start)
                                  : -1;
                int pre_st = (stats.min_start != std::numeric_limits<int>::max() &&
                              stats.first_st_start != std::numeric_limits<int>::max())
                                 ? (stats.first_st_start - stats.min_start)
                                 : -1;
                int st_span = (stats.first_st_start != std::numeric_limits<int>::max() &&
                               stats.last_st_end != std::numeric_limits<int>::min())
                                  ? (stats.last_st_end - stats.first_st_start)
                                  : -1;
                int store_span = (stats.first_tma_store_start != std::numeric_limits<int>::max() &&
                                  stats.last_tma_store_end != std::numeric_limits<int>::min())
                                     ? (stats.last_tma_store_end - stats.first_tma_store_start)
                                     : -1;
                double cp_avg = 0.0;
                int cp_count = 0;
                auto cp_it = tile_cp_rounds.find(key);
                if (cp_it != tile_cp_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : cp_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            cp_count++;
                        }
                    }
                    if (cp_count > 0) {
                        cp_avg = static_cast<double>(sum) / cp_count;
                    }
                }

                double load_mma_avg = 0.0;
                int load_mma_count = 0;
                auto comp_it = tile_compute_rounds.find(key);
                if (comp_it != tile_compute_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : comp_it->second) {
                        if (round.min_load_start != std::numeric_limits<int>::max() &&
                            round.max_mma_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_mma_end - round.min_load_start);
                            load_mma_count++;
                        }
                    }
                    if (load_mma_count > 0) {
                        load_mma_avg = static_cast<double>(sum) / load_mma_count;
                    }
                }
            *output_stream << std::left << std::setw(8) << key.tb_id
                      << std::setw(6) << stats.first_sm_id
                      << std::setw(8) << key.tile_id
                      << std::setw(10) << (stats.min_start == std::numeric_limits<int>::max() ? -1 : stats.min_start)
                      << std::setw(10) << (stats.max_end == std::numeric_limits<int>::min() ? -1 : stats.max_end)
                      << std::setw(10) << latency
                          << std::setw(12) << pre_st
                          << std::setw(10) << st_span
                          << std::setw(10) << store_span
                          << std::setw(12) << std::fixed << std::setprecision(2) << cp_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << load_mma_avg
                          << std::setw(12) << (stats.first_wgmma_issue == std::numeric_limits<int>::max()
                                                  ? -1
                                                  : stats.first_wgmma_issue)
                          << std::setw(12) << (std::to_string(stats.finished_count) + "/" +
                                               std::to_string(stats.node_count))
                          << std::setw(8) << stats.node_count << "\n";
            }
        }
    } else if (config.workload_type == WorkloadType::FA3 ||
               config.workload_type == WorkloadType::FlashDecoding) {
        struct TBKey {
            int tb_id;
            bool operator==(const TBKey& other) const {
                return tb_id == other.tb_id;
            }
        };
        struct TBKeyHash {
            std::size_t operator()(const TBKey& key) const {
                return std::hash<int>{}(key.tb_id);
            }
        };
        struct RoundSpanStats {
            int min_start;
            int max_end;
            RoundSpanStats()
                : min_start(std::numeric_limits<int>::max()),
                  max_end(std::numeric_limits<int>::min()) {}
        };
        std::unordered_map<TBKey, TBStats, TBKeyHash> tb_stats;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_wgmma1_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_mid_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_wgmma2_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_kload_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_vload_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_cons_loop_start_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_cons_loop_end_rounds;
        const bool is_flashdecoding =
            (config.workload_type == WorkloadType::FlashDecoding);
        for (auto* node : dag->nodes) {
            if (node->thread_block_id < 0) continue;
            TBKey key{node->thread_block_id};
            auto& stats = tb_stats[key];
            stats.node_count++;
            if (node->finished) stats.finished_count++;
            if (stats.first_sm_id < 0 && node->sm_id >= 0) {
                stats.first_sm_id = node->sm_id;
            }
            if (node->start >= 0) stats.min_start = std::min(stats.min_start, node->start);
            if (node->end >= 0) stats.max_end = std::max(stats.max_end, node->end);
            if (node->start >= 0) {
                if (node->op_type == OpType::ST_REG2SRAM) {
                    stats.first_st_start = std::min(stats.first_st_start, node->start);
                }
                if (node->op == "acc_o_div") {
                    stats.first_div_start = std::min(stats.first_div_start, node->start);
                }
                if ((!is_flashdecoding && node->op_type == OpType::CP_SRAM2DRAM_TMA) ||
                    (is_flashdecoding &&
                     node->op_type == OpType::ST_REG2DRAM &&
                     node->name.find("_OutPartial_Store_") != std::string::npos)) {
                    stats.first_tma_store_start =
                        std::min(stats.first_tma_store_start, node->start);
                }
            }
            if (node->end >= 0) {
                if (node->op_type == OpType::ST_REG2SRAM) {
                    stats.last_st_end = std::max(stats.last_st_end, node->end);
                }
                if (node->op == "acc_o_div") {
                    stats.last_div_end = std::max(stats.last_div_end, node->end);
                }
                if ((!is_flashdecoding && node->op_type == OpType::CP_SRAM2DRAM_TMA) ||
                    (is_flashdecoding &&
                     node->op_type == OpType::ST_REG2DRAM &&
                     node->name.find("_OutPartial_Store_") != std::string::npos)) {
                    stats.last_tma_store_end =
                        std::max(stats.last_tma_store_end, node->end);
                }
            }

            int outer_id = parse_outer_id(node->name);
            if (outer_id >= 0 && node->start >= 0 && node->end >= 0) {
                if (node->op_type == OpType::WGMMA &&
                    node->name.find("_WGMMA_SS_") != std::string::npos) {
                    auto& round = tb_wgmma1_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->op_type == OpType::WGMMA &&
                           node->name.find("_WGMMA_RS_") != std::string::npos) {
                    auto& round = tb_wgmma2_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_Softmax_") != std::string::npos) {
                    auto& round = tb_mid_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_K_Load") != std::string::npos) {
                    auto& round = tb_kload_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_V_Load") != std::string::npos) {
                    auto& round = tb_vload_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_ConsumerLoopStart_") != std::string::npos) {
                    auto& round = tb_cons_loop_start_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_ConsumerLoopEnd_") != std::string::npos) {
                    auto& round = tb_cons_loop_end_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                }
            }
        }
        if (!tb_stats.empty()) {
            *output_stream << "\nBlock Stats ("
                           << (is_flashdecoding ? "FlashDecoding" : "FA3")
                           << "):\n";
            *output_stream << std::left << std::setw(8) << "TB"
                      << std::setw(6) << "SM"
                      << std::setw(10) << "Start"
                      << std::setw(10) << "End"
                      << std::setw(10) << "Latency"
                      << std::setw(12) << "LoopStart"
                      << std::setw(12) << "LoopEnd"
                      << std::setw(12) << "KLoad"
                      << std::setw(12) << "VLoad"
                      << std::setw(12) << "Wgmma1"
                      << std::setw(12) << "Mid"
                      << std::setw(12) << "Wgmma2"
                      << std::setw(12) << "PreDiv"
                      << std::setw(10) << "Div"
                      << std::setw(10) << "St"
                      << std::setw(10) << "Store"
                      << std::setw(12) << "Finished"
                      << std::setw(8) << "Nodes" << "\n";
            *output_stream << std::string(168, '-') << "\n";
            std::vector<TBKey> keys;
            keys.reserve(tb_stats.size());
            for (const auto& [key, _] : tb_stats) keys.push_back(key);
            std::sort(keys.begin(), keys.end(),
                      [](const TBKey& a, const TBKey& b) {
                          return a.tb_id < b.tb_id;
                      });
            for (const auto& key : keys) {
                const auto& stats = tb_stats[key];
                int latency = (stats.min_start != std::numeric_limits<int>::max() &&
                               stats.max_end != std::numeric_limits<int>::min())
                                  ? (stats.max_end - stats.min_start)
                                  : -1;
                double kload_avg = 0.0;
                int kload_count = 0;
                auto k_it = tb_kload_rounds.find(key.tb_id);
                if (k_it != tb_kload_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : k_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            kload_count++;
                        }
                    }
                    if (kload_count > 0) {
                        kload_avg = static_cast<double>(sum) / kload_count;
                    }
                }

                double vload_avg = 0.0;
                int vload_count = 0;
                auto v_it = tb_vload_rounds.find(key.tb_id);
                if (v_it != tb_vload_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : v_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            vload_count++;
                        }
                    }
                    if (vload_count > 0) {
                        vload_avg = static_cast<double>(sum) / vload_count;
                    }
                }
                double wgmma1_avg = 0.0;
                int wgmma1_count = 0;
                auto w1_it = tb_wgmma1_rounds.find(key.tb_id);
                if (w1_it != tb_wgmma1_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : w1_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            wgmma1_count++;
                        }
                    }
                    if (wgmma1_count > 0) {
                        wgmma1_avg = static_cast<double>(sum) / wgmma1_count;
                    }
                }

                double mid_avg = 0.0;
                int mid_count = 0;
                auto mid_it = tb_mid_rounds.find(key.tb_id);
                if (mid_it != tb_mid_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : mid_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            mid_count++;
                        }
                    }
                    if (mid_count > 0) {
                        mid_avg = static_cast<double>(sum) / mid_count;
                    }
                }

                double wgmma2_avg = 0.0;
                int wgmma2_count = 0;
                auto w2_it = tb_wgmma2_rounds.find(key.tb_id);
                if (w2_it != tb_wgmma2_rounds.end()) {
                    long long sum = 0;
                    for (const auto& [_, round] : w2_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            wgmma2_count++;
                        }
                    }
                    if (wgmma2_count > 0) {
                        wgmma2_avg = static_cast<double>(sum) / wgmma2_count;
                    }
                }
                int loop_start = std::numeric_limits<int>::max();
                auto ls_it = tb_cons_loop_start_rounds.find(key.tb_id);
                if (ls_it != tb_cons_loop_start_rounds.end()) {
                    for (const auto& [_, round] : ls_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max()) {
                            loop_start = std::min(loop_start, round.min_start);
                        }
                    }
                }
                if (loop_start == std::numeric_limits<int>::max()) {
                    loop_start = -1;
                }
                int loop_end = std::numeric_limits<int>::min();
                auto le_it = tb_cons_loop_end_rounds.find(key.tb_id);
                if (le_it != tb_cons_loop_end_rounds.end()) {
                    for (const auto& [_, round] : le_it->second) {
                        if (round.max_end != std::numeric_limits<int>::min()) {
                            loop_end = std::max(loop_end, round.max_end);
                        }
                    }
                }
                if (loop_end == std::numeric_limits<int>::min()) {
                    loop_end = -1;
                }
                int pre_div = (stats.min_start != std::numeric_limits<int>::max() &&
                               stats.first_div_start != std::numeric_limits<int>::max())
                                  ? (stats.first_div_start - stats.min_start)
                                  : -1;
                int div_span = (stats.first_div_start != std::numeric_limits<int>::max() &&
                                stats.last_div_end != std::numeric_limits<int>::min())
                                   ? (stats.last_div_end - stats.first_div_start)
                                   : -1;
                int st_span = (stats.first_st_start != std::numeric_limits<int>::max() &&
                               stats.last_st_end != std::numeric_limits<int>::min())
                                  ? (stats.last_st_end - stats.first_st_start)
                                  : -1;
                int store_span = (stats.first_tma_store_start != std::numeric_limits<int>::max() &&
                                  stats.last_tma_store_end != std::numeric_limits<int>::min())
                                     ? (stats.last_tma_store_end - stats.first_tma_store_start)
                                     : -1;
                *output_stream << std::left << std::setw(8) << key.tb_id
                          << std::setw(6) << stats.first_sm_id
                          << std::setw(10) << (stats.min_start == std::numeric_limits<int>::max() ? -1 : stats.min_start)
                          << std::setw(10) << (stats.max_end == std::numeric_limits<int>::min() ? -1 : stats.max_end)
                          << std::setw(10) << latency
                          << std::setw(12) << loop_start
                          << std::setw(12) << loop_end
                          << std::setw(12) << std::fixed << std::setprecision(2) << kload_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << vload_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << wgmma1_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << mid_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << wgmma2_avg
                          << std::setw(12) << pre_div
                          << std::setw(10) << div_span
                          << std::setw(10) << st_span
                          << std::setw(10) << store_span
                          << std::setw(12) << (std::to_string(stats.finished_count) + "/" +
                                               std::to_string(stats.node_count))
                          << std::setw(8) << stats.node_count << "\n";
            }
        }
    } else if (config.workload_type == WorkloadType::ClusterReduce) {
        struct ReduceSpanStats {
            int min_start;
            int max_end;
            int node_count;
            int finished_count;
            ReduceSpanStats()
                : min_start(std::numeric_limits<int>::max()),
                  max_end(std::numeric_limits<int>::min()),
                  node_count(0),
                  finished_count(0) {}
        };
        auto classify_reduce = [](const std::string& name) -> const char* {
            // Ring-reduce naming in clusterfusion_crossbar.cpp
            if (name.find("RMS_Ring_") != std::string::npos ||
                name.find("RMSReduce") != std::string::npos) {
                return "RMS";
            }
            if (name.find("QKV_Ring_") != std::string::npos ||
                name.find("QKVReduce") != std::string::npos) {
                return "QKV";
            }
            if (name.find("SoftmaxStats_Ring_") != std::string::npos ||
                name.find("SoftmaxStatsReduce") != std::string::npos) {
                return "SoftmaxStats";
            }
            if (name.find("AttnOut_Ring_") != std::string::npos ||
                name.find("AttnOutReduce") != std::string::npos) {
                return "AttnOut";
            }
            return nullptr;
        };

        std::unordered_map<std::string, ReduceSpanStats> reduce_stats;
        for (auto* node : dag->nodes) {
            const char* key = classify_reduce(node->name);
            if (!key) continue;
            auto& stats = reduce_stats[key];
            stats.node_count++;
            if (node->finished) stats.finished_count++;
            if (node->start >= 0) stats.min_start = std::min(stats.min_start, node->start);
            if (node->end >= 0) stats.max_end = std::max(stats.max_end, node->end);
        }

        const std::vector<std::string> reduce_order = {
            "RMS", "QKV", "SoftmaxStats", "AttnOut"
        };
        long long total_reduce_cycles = 0;
        for (const auto& key : reduce_order) {
            auto it = reduce_stats.find(key);
            int start = -1;
            int end = -1;
            int cycles = 0;
            int nodes = 0;
            int finished_nodes = 0;
            if (it != reduce_stats.end()) {
                const auto& stats = it->second;
                nodes = stats.node_count;
                finished_nodes = stats.finished_count;
                if (stats.min_start != std::numeric_limits<int>::max() &&
                    stats.max_end != std::numeric_limits<int>::min()) {
                    start = stats.min_start;
                    end = stats.max_end;
                    cycles = end - start + 1;
                }
            }
            total_reduce_cycles += cycles;
            *output_stream << "[ClusterReduceStats] " << key
                           << " start=" << start
                           << " end=" << end
                           << " cycles=" << cycles
                           << " nodes=" << nodes
                           << " finished=" << finished_nodes << "\n";
        }
        *output_stream << "[ClusterReduceStats] total_cycles="
                       << total_reduce_cycles << "\n";
    } else if (config.workload_type == WorkloadType::FlashMLA) {
        struct TBKey {
            int tb_id;
            bool operator==(const TBKey& other) const {
                return tb_id == other.tb_id;
            }
        };
        struct TBKeyHash {
            std::size_t operator()(const TBKey& key) const {
                return std::hash<int>{}(key.tb_id);
            }
        };
        struct RoundSpanStats {
            int min_start;
            int max_end;
            RoundSpanStats()
                : min_start(std::numeric_limits<int>::max()),
                  max_end(std::numeric_limits<int>::min()) {}
        };
        std::unordered_map<TBKey, TBStats, TBKeyHash> tb_stats;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_wgmma1_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_mid_rounds;
        std::unordered_map<int, std::unordered_map<int, RoundSpanStats>> tb_wgmma2_rounds;

        for (auto* node : dag->nodes) {
            if (node->thread_block_id < 0) continue;
            TBKey key{node->thread_block_id};
            auto& stats = tb_stats[key];
            stats.node_count++;
            if (node->finished) stats.finished_count++;
            if (stats.first_sm_id < 0 && node->sm_id >= 0) {
                stats.first_sm_id = node->sm_id;
            }
            if (node->start >= 0) stats.min_start = std::min(stats.min_start, node->start);
            if (node->end >= 0) stats.max_end = std::max(stats.max_end, node->end);
            if (node->start >= 0) {
                if (node->op_type == OpType::ST_REG2SRAM &&
                    node->name.find("_ST_acco_") != std::string::npos) {
                    stats.first_st_start = std::min(stats.first_st_start, node->start);
                }
                if (node->op == "acc_o_norm") {
                    stats.first_div_start = std::min(stats.first_div_start, node->start);
                }
                if (node->op_type == OpType::CP_SRAM2DRAM_TMA) {
                    stats.first_tma_store_start =
                        std::min(stats.first_tma_store_start, node->start);
                }
            }
            if (node->end >= 0) {
                if (node->op_type == OpType::ST_REG2SRAM &&
                    node->name.find("_ST_acco_") != std::string::npos) {
                    stats.last_st_end = std::max(stats.last_st_end, node->end);
                }
                if (node->op == "acc_o_norm") {
                    stats.last_div_end = std::max(stats.last_div_end, node->end);
                }
                if (node->op_type == OpType::CP_SRAM2DRAM_TMA) {
                    stats.last_tma_store_end =
                        std::max(stats.last_tma_store_end, node->end);
                }
            }

            int outer_id = parse_outer_id(node->name);
            if (outer_id >= 0 && node->start >= 0 && node->end >= 0) {
                if (node->op_type == OpType::WGMMA &&
                    (node->name.find("_WGMMA_QK_") != std::string::npos ||
                     node->name.find("_WGMMA_QpeKpe_") != std::string::npos)) {
                    auto& round = tb_wgmma1_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->op_type == OpType::WGMMA &&
                           node->name.find("_WGMMA_PV_") != std::string::npos) {
                    auto& round = tb_wgmma2_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                } else if (node->name.find("_Softmax_") != std::string::npos) {
                    auto& round = tb_mid_rounds[node->thread_block_id][outer_id];
                    round.min_start = std::min(round.min_start, node->start);
                    round.max_end = std::max(round.max_end, node->end);
                }
            }
        }
        if (!tb_stats.empty()) {
            *output_stream << "\nBlock Stats (FlashMLA):\n";
            *output_stream << std::left << std::setw(8) << "TB"
                      << std::setw(6) << "SM"
                      << std::setw(10) << "Start"
                      << std::setw(10) << "End"
                      << std::setw(10) << "Latency"
                      << std::setw(14) << "MainLoopStart"
                      << std::setw(12) << "Wgmma1"
                      << std::setw(12) << "Mid"
                      << std::setw(12) << "Wgmma2"
                      << std::setw(12) << "PreNorm"
                      << std::setw(10) << "Norm"
                      << std::setw(10) << "St"
                      << std::setw(10) << "Store"
                      << std::setw(12) << "Finished"
                      << std::setw(8) << "Nodes" << "\n";
            *output_stream << std::string(168, '-') << "\n";
            std::vector<TBKey> keys;
            keys.reserve(tb_stats.size());
            for (const auto& [key, _] : tb_stats) keys.push_back(key);
            std::sort(keys.begin(), keys.end(),
                      [](const TBKey& a, const TBKey& b) {
                          return a.tb_id < b.tb_id;
                      });
            for (const auto& key : keys) {
                const auto& stats = tb_stats[key];
                int latency = (stats.min_start != std::numeric_limits<int>::max() &&
                               stats.max_end != std::numeric_limits<int>::min())
                                  ? (stats.max_end - stats.min_start)
                                  : -1;

                auto avg_span = [&](const std::unordered_map<int, std::unordered_map<int, RoundSpanStats>>& rounds,
                                    int tb_id) -> double {
                    auto it = rounds.find(tb_id);
                    if (it == rounds.end()) return 0.0;
                    long long sum = 0;
                    int count = 0;
                    for (const auto& [_, round] : it->second) {
                        if (round.min_start != std::numeric_limits<int>::max() &&
                            round.max_end != std::numeric_limits<int>::min()) {
                            sum += (round.max_end - round.min_start);
                            count++;
                        }
                    }
                    return count > 0 ? static_cast<double>(sum) / count : 0.0;
                };

                double wgmma1_avg = avg_span(tb_wgmma1_rounds, key.tb_id);
                double mid_avg = avg_span(tb_mid_rounds, key.tb_id);
                double wgmma2_avg = avg_span(tb_wgmma2_rounds, key.tb_id);
                int main_loop_start = std::numeric_limits<int>::max();
                auto w1_it = tb_wgmma1_rounds.find(key.tb_id);
                if (w1_it != tb_wgmma1_rounds.end()) {
                    for (const auto& [_, round] : w1_it->second) {
                        if (round.min_start != std::numeric_limits<int>::max()) {
                            main_loop_start = std::min(main_loop_start, round.min_start);
                        }
                    }
                }
                if (main_loop_start == std::numeric_limits<int>::max()) {
                    main_loop_start = -1;
                }

                int prenorm = (stats.min_start != std::numeric_limits<int>::max() &&
                               stats.first_div_start != std::numeric_limits<int>::max())
                                  ? (stats.first_div_start - stats.min_start)
                                  : -1;
                int norm_span = (stats.first_div_start != std::numeric_limits<int>::max() &&
                                 stats.last_div_end != std::numeric_limits<int>::min())
                                    ? (stats.last_div_end - stats.first_div_start)
                                    : -1;
                int st_span = (stats.first_st_start != std::numeric_limits<int>::max() &&
                               stats.last_st_end != std::numeric_limits<int>::min())
                                  ? (stats.last_st_end - stats.first_st_start)
                                  : -1;
                int store_span = (stats.first_tma_store_start != std::numeric_limits<int>::max() &&
                                  stats.last_tma_store_end != std::numeric_limits<int>::min())
                                     ? (stats.last_tma_store_end - stats.first_tma_store_start)
                                     : -1;

                *output_stream << std::left << std::setw(8) << key.tb_id
                          << std::setw(6) << stats.first_sm_id
                          << std::setw(10) << (stats.min_start == std::numeric_limits<int>::max() ? -1 : stats.min_start)
                          << std::setw(10) << (stats.max_end == std::numeric_limits<int>::min() ? -1 : stats.max_end)
                          << std::setw(10) << latency
                          << std::setw(14) << main_loop_start
                          << std::setw(12) << std::fixed << std::setprecision(2) << wgmma1_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << mid_avg
                          << std::setw(12) << std::fixed << std::setprecision(2) << wgmma2_avg
                          << std::setw(12) << prenorm
                          << std::setw(10) << norm_span
                          << std::setw(10) << st_span
                          << std::setw(10) << store_span
                          << std::setw(12) << (std::to_string(stats.finished_count) + "/" +
                                               std::to_string(stats.node_count))
                          << std::setw(8) << stats.node_count << "\n";
            }
        }
    }

    std::int64_t matrix_instructions = 0, flops = 0, vector_elements = 0, logical_bytes = 0, output_bytes = 0;
    std::size_t issued_nodes = 0;
    std::map<OpType, std::int64_t> transfer_bytes;
    struct CostTotals { std::int64_t valid=0, executed=0; double service=0; };
    std::map<std::string,CostTotals> costs;
    std::map<std::pair<std::string, int>, std::uint64_t> source_requests;
    for (const auto* node : dag->nodes) {
        issued_nodes += node->issue_cycle >= 0;
        const int leader = node->issue_group_leader_warp >= 0 ? node->issue_group_leader_warp :
                           node->warp_id - node->warp_id % node->participants;
        const bool owns_work = node->warp_id == leader;
        if (node->global_request_bytes)
            source_requests[{node->op, node->matrix_id}] += node->global_request_bytes;
        if (node->finished && owns_work && !node->cost_source.empty()) {
            std::ostringstream key;
            key << node->execution_pipeline << '/' << node->op << '/' << element_type_name(node->data_type);
            std::int64_t valid=0, executed=0;
            if (const auto* v=std::get_if<VectorWork>(&node->work)) {
                key << "->" << element_type_name(v->result_type.value_or(node->data_type))
                    << " unit=" << node->work_unit << " grain=" << node->execution_granularity
                    << " scope=" << (v->lowered ? "warp_command" : "logical_range")
                    << " rate=" << node->service_elements_per_cycle << " tail=" << node->service_tail_cycles;
                int multiplier=std::max(1,node->flops_per_element);
                valid=std::int64_t(v->elements)*multiplier; executed=std::int64_t(node->execution_elements)*multiplier;
                if (node->work_unit == "exchange") {
                    valid=(v->elements+node->execution_granularity-1)/node->execution_granularity;
                    executed=node->execution_elements/node->execution_granularity;
                }
            } else if (const auto* m=std::get_if<MatrixWork>(&node->work)) {
                key << " input=" << element_type_name(m->input) << " unit=flop shape="
                    << node->matrix_m << 'x' << node->matrix_n << 'x' << node->matrix_k
                    << " II=" << node->issue_interval << " L=" << node->result_latency
                    << " read=" << node->read_latency;
                valid=2LL*m->m*m->n*m->k;
                executed=2LL*node->matrix_quanta*node->matrix_m*node->matrix_n*node->matrix_k;
            }
            key << " source=" << node->cost_source;
            auto& total=costs[key.str()]; total.valid+=valid; total.executed+=executed; total.service+=node->fu_service_cycles;
        }
        if (auto work = std::get_if<MatrixWork>(&node->work); node->finished && work) {
            if (owns_work) {
                matrix_instructions += node->matrix_quanta;
                flops += 2LL * work->m * work->n * work->k;
            }
        } else if (auto work = std::get_if<VectorWork>(&node->work); node->finished && work) {
            vector_elements += work->elements;
        } else if (node->finished && std::holds_alternative<TransferWork>(node->work)) {
            auto bytes = static_cast<std::int64_t>(node->tile.element_count()) * node->element_size_bytes();
            logical_bytes += bytes;
            transfer_bytes[node->op_type] += bytes;
            if (node->op_type == OpType::ST_REG2DRAM && node->op != "ppu15.spill_store")
                output_bytes += bytes;
        }
        if (!config.silence_mode) {
            int scheduler = node->warp_id % config.architecture.schedulers_per_cu;
            bool copy = node->op_type == OpType::CP_DRAM2SRAM_TMA || node->op_type == OpType::CP_SRAM2DRAM_TMA;
            std::string unit = copy ? "CopyCommand" : node->execution_pipeline;
            *output_stream << "node=" << node->id << " CU=" << node->sm_id << " warp=" << node->warp_id
                           << " scheduler=" << scheduler << " FU=" << unit << "[" << node->first_fu_instance
                           << "] op=" << node->op;
            if (!node->batch_fu_instances.empty()) {
                *output_stream << " FU_by_batch=";
                for (size_t i = 0; i < node->batch_fu_instances.size(); ++i)
                    *output_stream << (i ? "," : "") << node->batch_fu_instances[i];
            }
            if (auto m = std::get_if<MatrixWork>(&node->work))
                *output_stream << " fragment=(" << node->matrix_id << ',' << node->tile.r_off
                               << ',' << node->tile.c_off << ',' << node->tile.r << ',' << node->tile.c << ')'
                               << " collective=" << node->collective_id << " shape=" << m->m << 'x' << m->n << 'x' << m->k
                               << " input=" << static_cast<int>(m->input) << " acc=" << static_cast<int>(m->accumulator)
                               << " operands=" << m->operand_a << ',' << m->operand_b << " participants=" << node->participants;
            if (auto v = std::get_if<VectorWork>(&node->work))
                *output_stream << " elements=" << v->elements << " axis=" << v->reduction_axis
                               << " reduction_length=" << v->reduction_length;
            if (std::holds_alternative<TransferWork>(node->work)) {
                std::int64_t strides[Tile::kMaxDims]{};
                compute_matrix_strides(*node, node->tile.ndims, strides);
                *output_stream << " element_bytes=" << node->element_size_bytes()
                               << " layout=" << static_cast<int>(node->layout)
                               << " memory_id=" << node->matrix_id << " dimensions(offset,size,stride)=";
                for (int d = 0; d < node->tile.ndims; ++d)
                    *output_stream << '(' << node->tile.off(d) << ',' << node->tile.dim(d) << ',' << strides[d] << ')';
                *output_stream << " logical_bytes=" << node->tile.element_count() * node->element_size_bytes();
            }
            if (std::holds_alternative<VectorWork>(node->work)) {
                auto* pipe = node_id_to_sp[node->id]->sp_scheduler->pipeline_map.at(node->execution_pipeline);
                *output_stream << " batch_elements=" << (node->batch_elements > 0 ? node->batch_elements : pipe->pipeline_throughput)
                               << " element_bytes=" << node->element_size_bytes();
            }
            *output_stream << " command/issued/read/result=";
            for (int timestamp : node->event_cycles) *output_stream << ' ' << timestamp;
            *output_stream << "\n";
        }
    }
    *output_stream << "Matrix instructions: " << matrix_instructions << ", FLOP: " << flops
                   << ", vector elements: " << vector_elements << ", logical transfer bytes: " << logical_bytes << "\n";
    for (const auto& [key,total] : costs)
        *output_stream << "Compute cost " << key << " valid=" << total.valid << " executed=" << total.executed
                       << " service_cycles=" << total.service << '\n';
    if (config.workload_type == WorkloadType::PPU_GEMM || config.workload_type == WorkloadType::PPU_DEVICE_IR) {
        *output_stream << "Logical bytes (AIU to TSM / TSM to registers / output store): "
                       << transfer_bytes[OpType::CP_DRAM2SRAM_TMA] << " / "
                       << transfer_bytes[OpType::LD_SRAM2REG] << " / "
                       << output_bytes << "\n";
        *output_stream << "Global source request bytes by operation/tensor:";
        for (const auto& [key, bytes] : source_requests)
            *output_stream << ' ' << key.first << ',' << key.second << ',' << bytes;
        *output_stream << '\n';
    }
    auto cache_stats = [&](const L2Cache& cache) {
        *output_stream << " request/hit/downstream bytes: " << cache.request_bytes << '/'
                       << cache.hit_bytes << '/' << cache.downstream_bytes
                       << ", downstream read/write bytes: " << cache.downstream_read_bytes
                       << '/' << cache.downstream_write_bytes
                       << ", demand/write-allocate read bytes: "
                       << cache.downstream_read_bytes - cache.downstream_write_allocate_read_bytes
                       << '/' << cache.downstream_write_allocate_read_bytes
                       << ", dirty writeback bytes: " << cache.downstream_writeback_bytes
                       << ", completed write/writeback bytes: " << cache.completed_downstream_write_bytes
                       << '/' << cache.completed_downstream_writeback_bytes
                       << ", last downstream write/writeback cycles: " << cache.last_downstream_write_cycle
                       << '/' << cache.last_downstream_writeback_cycle
                       << ", read lookups/hits/merged misses: " << cache.read_lookups
                       << '/' << cache.read_hits << '/' << cache.read_merged_misses
                       << ", read lookup/hit bytes: " << cache.read_lookup_bytes
                       << '/' << cache.read_hit_bytes << "\n";
    };
    auto flow_stats = [&](const std::string& name, const L2Cache& cache) {
        if (!config.architecture.charge_global_payload_bytes) return;
        *output_stream << "Cache flow " << name << ": inflight limit/peak/current="
                       << cache.inflight_limit << '/' << cache.peak_requests << '/' << cache.outstanding_requests
                       << ", writeback byte limit/peak/current=" << cache.writeback_limit_bytes << '/'
                       << cache.peak_writeback_bytes << '/' << cache.writeback_bytes
                       << ", inflight-full/writeback-blocked/ingress-full cycles=" << cache.inflight_full_cycles << '/'
                       << cache.writeback_blocked_cycles << '/' << cache.ingress_full_cycles << '\n';
    };
    *output_stream << "Cache initial state: cold\n";
    for (size_t i = 0; i < simulated_gpu->kvd_caches.size(); ++i) {
        *output_stream << "KVD cache " << i;
        cache_stats(*simulated_gpu->kvd_caches[i]);
        flow_stats("KVD " + std::to_string(i), *simulated_gpu->kvd_caches[i]);
    }
    for (size_t i = 0; i < simulated_gpu->local_caches.size(); ++i) {
        *output_stream << "Local cache " << i;
        cache_stats(*simulated_gpu->local_caches[i]);
        flow_stats("CE " + std::to_string(i), *simulated_gpu->local_caches[i]);
    }
    *output_stream << "Device cache";
    cache_stats(*simulated_gpu->l2);
    flow_stats("LLC", *simulated_gpu->l2);
    if (const auto* port = simulated_gpu->l2->fabric.get()) {
        const auto precision = output_stream->precision();
        *output_stream << std::setprecision(12);
        for (size_t ce = 0; ce < port->stats.size(); ++ce) {
            const auto& s = port->stats[ce];
            *output_stream << "Fabric CE " << ce << " read_bytes=" << s.read_bytes << " write_bytes=" << s.write_bytes
                           << " active_cycles=" << s.active_cycles << " wait_cycles=" << s.wait_cycles
                           << " blocked_cycles=" << s.blocked_cycles
                           << " average_bytes_per_cycle=" << (cycle ? (s.read_bytes+s.write_bytes)/cycle : 0) << "\n";
        }
        *output_stream << "Memory fabric drain cycle: " << cycle << "\n";
        output_stream->precision(precision);
    }
    if (all_stores_started && last_store_start >= 0)
        *output_stream << "Last logical output store start cycle: " << last_store_start << "\n";
    if (all_store_transactions_issued && last_store_transactions >= 0)
        *output_stream << "Last output write transaction accepted by cache cycle: "
                       << last_store_transactions << "\n";
    if (finished == static_cast<int>(dag->nodes.size()))
        *output_stream << "Kernel completion cycle (all nodes retired): "
                       << (kernel_completion_cycle >= 0 ? kernel_completion_cycle : cycle) << "\n";
    *output_stream << "Total cycles: " << total_cycles << "\n";
    *output_stream << "Finished: " << finished << "/" << dag->nodes.size() << "\n";
    *output_stream << "Nodes planned/issued/retired: " << dag->nodes.size() << '/' << issued_nodes << '/' << finished << "\n";
    if (!kernel_time_line.empty()) {
        *output_stream << kernel_time_line << "\n";
    }



    if (!config.silence_mode) {
        *output_stream << "\nRegister Usage:\n";
        for (auto* sm_inst : simulated_gpu->sms) {
            for (auto* sp : sm_inst->sps) {
                // Check active warps for this subpartition
                std::set<int> issued_warps;
                for (auto& [id, n] : sp->sp_scheduler->node_dict)
                    if (n->issue_cycle >= 0) issued_warps.insert(n->warp_id);
                std::vector<int> active_warps(issued_warps.begin(), issued_warps.end());
                if (!active_warps.empty()) {
                    *output_stream << "  SM" << sm_inst->sm_id << " SP" << sp->subpartition_id
                              << " (Warps ";
                    for (size_t i = 0; i < active_warps.size(); ++i) {
                        *output_stream << active_warps[i];
                        if (i < active_warps.size() - 1) *output_stream << ",";
                    }
                    *output_stream << "): " << sp->sp_register->register_totally_used
                              << " / " << sp->sp_register->register_size << " bytes\n";
                }
            }
        }
        *output_stream << std::string(120, '=') << "\n";
    }
}

} // namespace GTSim
