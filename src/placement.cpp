#include "simulator.h"

namespace GTSim {

Placement prepare_device(DAG& dag, const SimulatorConfig& cfg) {
    const auto& arch = cfg.architecture;
    if (arch.shared_requests_per_cycle < 0 || arch.cache_inflight_requests <= 0 || arch.cache_writeback_bytes <= 0 ||
        arch.local_cache.inflight_requests <= 0 || arch.local_cache.writeback_bytes <= 0 ||
        arch.kvd_cache.inflight_requests <= 0 || arch.kvd_cache.writeback_bytes <= 0)
        throw std::invalid_argument("invalid memory flow-control limits");
    if (cfg.num_sms <= 0 || arch.schedulers_per_cu <= 0 || cfg.max_concurrent_blocks_per_sm <= 0)
        throw std::invalid_argument(arch.name + ": empty execution topology");
    std::set<std::string> pipelines{"LD", "ST", "Tensor", "SIMD", "SFU", "SHFL"};
    for (const auto& [name, p] : arch.pipelines) {
        if (name.empty() || name == "CopyCommand" || !pipelines.insert(name).second ||
            p.elements_per_batch <= 0 || p.elements_per_cycle <= 0 || p.tail_latency_cycles < 0)
            throw std::invalid_argument(arch.name + ": invalid FU pipeline " + name);
    }
    for (const auto& [kind, count] : arch.fu_instances)
        if ((!pipelines.count(kind) && kind != "CopyCommand") ||
            count <= 0)
            throw std::invalid_argument(arch.name + ": invalid instance count for " + kind);
    if (arch.async_load_destination != CopyDestination::EndToEnd &&
        (cfg.sram_bandwidth_bytes_per_cycle <= 0 || cfg.sram_queue_depth <= 0 ||
         (arch.async_load_destination == CopyDestination::DedicatedWritePort &&
          arch.dedicated_write_bytes_per_cycle <= 0)))
        throw std::invalid_argument(arch.name + ": invalid async destination write port");
    const auto& local = arch.local_cache;
    const auto& kvd = arch.kvd_cache;
    auto invalid_level = [&](const LocalCacheConfig& level) {
        return level.cus_per_cache < 0 || (level.cus_per_cache > 0 &&
               (level.capacity_bytes < cfg.l2_line_size_bytes || level.queue_depth <= 0 ||
                level.read_write_bytes_per_cycle <= 0 || level.write_bytes_per_cycle <= 0 ||
                level.latency_cycles < 0 || level.fabric_read_bytes_per_cycle < 0));
    };
    if (cfg.l2_line_size_bytes <= 0 || cfg.l2_queue_depth <= 0 ||
        cfg.l2_write_bandwidth_bytes_per_cycle <= 0 || cfg.l2_bandwidth_bytes_per_cycle <= 0 ||
        cfg.core_frequency_mhz <= 0 || cfg.dram_frequency_mhz <= 0 ||
        invalid_level(local) || invalid_level(kvd))
        throw std::invalid_argument(arch.name + ": invalid cache configuration");
    if (local.cus_per_cache > 0 && kvd.cus_per_cache > local.cus_per_cache)
        throw std::invalid_argument(arch.name + ": KVD sharing group cannot cross a CE");
    std::map<int, int> owners;
    std::map<int, std::set<int>> warps;
    std::vector<bool> seen(dag.nodes.size());
    ArrayPool<int> service_arrays;
    for (auto* n : dag.nodes) {
        auto bad = [&](const std::string& reason) {
            throw std::invalid_argument(arch.name + ": node " + n->name + ": " + reason);
        };
        if (n->id < 0 || static_cast<size_t>(n->id) >= seen.size() || seen[n->id])
            bad("node IDs must be unique and dense");
        seen[n->id] = true;
        if (!n->has_placement) n->placement_hint = n->sm_id;
        n->sm_id = n->placement_hint;
        n->has_placement = true;
        n->finished = false;
        n->start = n->end = n->issue_cycle = n->tma_issue_complete_cycle = -1;
        n->ready_cycle = n->pending_transactions = n->total_transactions = n->next_transaction_index = 0;
        n->accepted_transactions = n->expected_requests = 0;
        n->global_request_bytes = 0;
        n->event_cycles.fill(-1);
        n->first_fu_instance = -1;
        n->fu_service_cycles = 0;
        n->batch_fu_instances.clear();
        arch.bind(*n);
        if (cfg.schedule_policy == SchedulePolicy::Component && n->participants > 1)
            bad("component execution requires explicitly lowered collective work");
        if (n->op_type != OpType::BARRIER && !pipelines.count(n->execution_pipeline))
            bad("unknown functional unit");
        if (std::holds_alternative<TransferWork>(n->work) && n->tile.empty())
            bad("empty transfer tile");
        if (n->op_type == OpType::OTHER) bad("no execution model");
        if ((n->op_type == OpType::LD_SRAM2REG_DSM || n->op_type == OpType::ST_REG2SRAM_DSM)
            && !cfg.noc_enabled) bad("DSM route disabled");
        const bool sram_read = n->op_type == OpType::LD_SRAM2REG || n->op_type == OpType::LD_SRAM2REG_DSM;
        n->sram_subop_bytes.clear();
        n->sram_bank_penalties.clear();
        if (sram_read || n->op_type == OpType::ST_REG2SRAM || n->op_type == OpType::ST_REG2SRAM_DSM) {
            std::vector<int> bytes, penalties;
            compute_sram_subops(*n, get_access_granularity_bytes(*n), &bytes,
                                (sram_read || n->count_distinct_bank_words) ? &penalties : nullptr,
                                cfg.sram_bandwidth_bytes_per_cycle);
            n->sram_subop_bytes = service_arrays.get(std::move(bytes));
            n->sram_bank_penalties = service_arrays.get(std::move(penalties));
        }
        for (const auto* deps : {&n->depends_on, &n->issue_depends_on})
            for (int id : *deps) if (!dag.nodes_dict.count(id)) bad("missing dependency");
        for (const auto& edge : n->event_edges)
            if (!dag.nodes_dict.count(edge.target)) bad("missing event target");
        if (n->segment_bytes < 0 || (n->segment_bytes > 0 &&
            (cfg.l2_line_size_bytes % n->segment_bytes != 0 ||
             n->segment_bytes < n->element_size_bytes()))) bad("invalid transaction granularity");
        if (n->thread_block_id < 0) n->thread_block_id = 0;
        if (n->warp_id < 0 || n->sm_id < -1 || n->sm_id >= cfg.num_sms) bad("invalid placement");
        int& owner = owners.try_emplace(n->thread_block_id, -1).first->second;
        if (n->sm_id >= 0) {
            if (owner >= 0 && owner != n->sm_id) bad("conflicting block placement hints");
            owner = n->sm_id;
        }
        warps[n->thread_block_id].insert(n->warp_id);
    }
    std::map<std::pair<int,std::int64_t>, std::vector<DAGNode*>> groups;
    for (auto* n : dag.nodes) {
        n->collective_members.clear();
        if (n->participants == 1) continue;
        int leader = n->issue_group_leader_warp;
        if (leader < 0) leader = n->warp_id - n->warp_id % n->participants;
        int member = n->warp_id - leader;
        auto error = [&](const char* why) {
            throw std::invalid_argument(arch.name + ": block " + std::to_string(n->thread_block_id) +
                " " + n->op + " collective " + std::to_string(n->collective_id) + " node " + n->name + ": " + why);
        };
        if (n->collective_id < 0) error("missing dynamic instruction ID");
        auto& members = groups.try_emplace({n->thread_block_id,n->collective_id}, n->participants, nullptr).first->second;
        if (members.size() != static_cast<size_t>(n->participants) || member < 0 || member >= n->participants ||
            (n->issue_group_member_index >= 0 && n->issue_group_member_index != member))
            error("invalid participant index/count");
        if (members[member]) error("duplicate participant");
        members[member] = n;
    }
    for (auto& [key, members] : groups) {
        auto* leader = members.front();
        for (size_t i = 0; i < members.size(); ++i) {
            auto* n = members[i];
            if (!leader || !n || n->op != leader->op || n->warp_id != leader->warp_id + int(i))
                throw std::invalid_argument(arch.name + ": block " + std::to_string(key.first) +
                    " collective " + std::to_string(key.second) + ": missing or inconsistent participant");
        }
        leader->collective_members = std::move(members);
    }
    int next = 0;
    for (auto& [block, owner] : owners) {
        if (owner < 0) owner = next;
        next = (owner + 1) % cfg.num_sms;
        auto& need = dag.block_resources[block];
        int used = static_cast<int>(warps.at(block).size());
        if (need.warps == 0) need.warps = used;
        if (need.warps < used || need.warps > arch.capacity.warps ||
            need.register_bytes < 0 || need.register_bytes > arch.capacity.register_bytes ||
            need.shared_bytes < 0 || need.shared_bytes > arch.capacity.shared_bytes)
            throw std::invalid_argument(arch.name + ": block " + std::to_string(block) +
                                        " cannot fit CU resources");
    }
    Placement placed(cfg.num_sms, std::vector<std::vector<DAGNode*>>(arch.schedulers_per_cu));
    for (auto* n : dag.nodes) {
        n->sm_id = owners.at(n->thread_block_id);
        placed[n->sm_id][n->warp_id % arch.schedulers_per_cu].push_back(n);
    }
    return placed;
}
} // namespace GTSim
