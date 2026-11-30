#include "architecture.h"
#include "memory.h"
#include <algorithm>

namespace GTSim {

Architecture::Architecture() {
    instructions = {
        {"mma", {OpType::MMA, "Tensor"}},
        {"wgmma.m64n64k16", {OpType::WGMMA, "Tensor", 4}},
        {"ld.sram2reg", {OpType::LD_SRAM2REG, "LD"}},
        {"ld.sram2reg_dsm", {OpType::LD_SRAM2REG_DSM, "LD"}},
        {"ld.dram2reg", {OpType::LD_DRAM2REG, "LD"}},
        {"st.reg2sram", {OpType::ST_REG2SRAM, "ST"}},
        {"st.reg2sram_dsm", {OpType::ST_REG2SRAM_DSM, "ST"}},
        {"st.reg2dram", {OpType::ST_REG2DRAM, "ST"}},
        {"cp.dram2sram", {OpType::CP_DRAM2SRAM, "LD"}},
        {"cp.sram2dram", {OpType::CP_SRAM2DRAM, "ST"}},
        {"cp.dram2sram_tma", {OpType::CP_DRAM2SRAM_TMA, "LD"}},
        {"cp.sram2dram_tma", {OpType::CP_SRAM2DRAM_TMA, "ST"}},
        {"barrier", {OpType::BARRIER, ""}},
        {"compute", {OpType::COMPUTE, "SIMD"}}
    };
    auto& matrix = instructions.at("wgmma.m64n64k16");
    matrix.m = 64;
    matrix.n = 64;
    matrix.k = 16;
    for (auto op : {"local_max", "reduce_max", "merge_max", "local_sum", "reduce_sum",
                    "merge_sum", "logsum", "acc_o_scale", "acc_s_cast"}) {
        instructions.emplace(op, InstructionModel{OpType::COMPUTE, "SIMD"});
    }
    for (auto op : {"shfl_max", "shfl_sum"})
        instructions.emplace(op, InstructionModel{OpType::COMPUTE, "SHFL"});
    for (auto op : {"scores_scale", "exp2", "acc_o_div"})
        instructions.emplace(op, InstructionModel{OpType::COMPUTE, "SFU"});
}

InstructionModel Architecture::instruction_model(const std::string& mnemonic) const {
    auto model = instructions.at(mnemonic);
    if (model.use_matrix_cost) {
        auto found = matrix_costs.find({model.input, model.accumulator});
        if (found == matrix_costs.end())
            throw std::invalid_argument("missing matrix cost for " + mnemonic);
        const auto& cost = found->second;
        if (model.m != cost.m || model.n != cost.n || model.k != cost.k)
            throw std::invalid_argument("cube shape does not match instruction encoding: " + mnemonic);
        model.issue_interval = cost.ii;
        model.result_latency = cost.latency;
        model.read_latency = cost.read_latency;
        model.cost_source = cost.source;
    }
    return model;
}

void Architecture::bind(DAGNode& node) const {
    auto reject = [&](const std::string& reason) {
        throw std::invalid_argument(name + ": node " + std::to_string(node.id) + " (" +
                                    node.name + ", " + node.op + "): " + reason);
    };
    auto found = instructions.find(node.op);
    if (found == instructions.end()) reject("unsupported instruction or access path");
    const auto resolved = found->second.use_matrix_cost
        ? std::optional<InstructionModel>(instruction_model(node.op)) : std::nullopt;
    const auto& model = resolved ? *resolved : found->second;
    if (!model.types.count(node.data_type)) reject("unsupported element type");
    if (!node.pipeline_type.empty() && node.pipeline_type != model.pipeline)
        reject("pipeline does not match instruction model");
    if (model.participants < 1 || model.issue_interval < 0 || model.result_latency < -1 || model.result_latency == 0 ||
        model.read_latency < -1 || model.batch_elements < 0 ||
        (model.result_latency >= 0 && model.read_latency > model.result_latency))
        reject("invalid timing or group size");
    const bool work_rate = work_rate_pipelines.count(model.pipeline) != 0;
    if ((work_rate && (model.operation != OpType::COMPUTE || model.issue_interval || model.result_latency >= 0)) ||
        model.service_elements_per_cycle < 0 || model.service_tail_cycles < -1 ||
        (!work_rate && (model.service_elements_per_cycle || model.service_tail_cycles >= 0)))
        reject("invalid component work rate");
    if (model.participants > 1 && model.issue_interval == 0 && !model.time_by_fragment_width)
        reject("missing cooperative timing: set issue_interval or time_by_fragment_width");
    if (node.tile.ndims < 1 || node.tile.ndims > Tile::kMaxDims) reject("invalid tile.ndims");
    if (node.issue_group_size > 0 && node.issue_group_size != model.participants)
        reject("unsupported participant count");
    node.participants = model.participants;
    node.op_type = model.operation;
    node.execution_pipeline = model.pipeline;
    node.issue_interval = model.issue_interval;
    node.result_latency = model.result_latency;
    node.read_latency = model.read_latency;
    node.batch_elements = model.batch_elements;
    node.service_elements_per_cycle = model.service_elements_per_cycle;
    node.service_tail_cycles = model.service_tail_cycles;
    node.execution_elements = 0;
    node.execution_granularity = 1;
    node.matrix_quanta = 1;
    node.matrix_accumulator_ready.clear();
    node.cost_source.clear(); node.work_unit.clear(); node.flops_per_element = 0;
    const bool copy = model.operation == OpType::CP_DRAM2SRAM_TMA || model.operation == OpType::CP_SRAM2DRAM_TMA;
    if ((copy || model.operation == OpType::BARRIER) && model.participants != 1)
        reject("collective command needs an explicit barrier and a single issuing warp");
    if (copy && (model.result_latency >= 0 || model.read_latency >= 0))
        reject("copy completion and reads are determined by the transfer path");
    const bool matrix = model.operation == OpType::MMA || model.operation == OpType::WGMMA ||
                        model.operation == OpType::TCGEN05_MMA;
    if (matrix) {
        if (!std::holds_alternative<std::monostate>(node.work) &&
            !std::holds_alternative<MatrixWork>(node.work)) reject("matrix instruction requires MatrixWork");
        auto* logical = std::get_if<MatrixWork>(&node.work);
        if (logical && logical->logical_tile) {
            if (node.op != "ppu15.matrix_tile") reject("logical tile requires matrix_tile instruction");
            auto cost = matrix_costs.find({logical->input,logical->accumulator});
            if (cost == matrix_costs.end() || node.data_type != logical->accumulator)
                reject("unsupported logical matrix precision");
            const auto& c = cost->second;
            if (c.m<=0 || c.n<=0 || c.k<=0 || c.ii<=0 || c.latency<=0 || c.read_latency<0 || c.read_latency>c.latency)
                reject("invalid logical matrix cost");
            if (logical->m < 0 || logical->n < 0 || logical->k < 0) reject("negative matrix extent");
            auto ceil = [](int size,int grain) { return size ? 1LL+(size-1)/grain : 0LL; };
            auto mn = ceil(logical->m,c.m)*ceil(logical->n,c.n);
            auto depth = ceil(logical->k,c.k);
            if (mn && depth > std::numeric_limits<int>::max()/mn) reject("matrix quantum count exceeds model range");
            auto count = mn*depth;
            node.matrix_quanta = static_cast<int>(count);
            node.matrix_m=c.m; node.matrix_n=c.n; node.matrix_k=c.k;
            node.issue_interval=c.ii; node.result_latency=c.latency; node.read_latency=c.read_latency;
            node.cost_source=c.source; node.work_unit="flop";
            // K steps share accumulators. Interleave independent MN fragments,
            // but never reuse one before its preceding result is available.
            if (count) node.matrix_accumulator_ready.assign(static_cast<size_t>(mn),0);
            else { node.op_type=OpType::BARRIER; node.result_latency=1; }
        } else {
            if (model.m <= 0 || model.n <= 0 || model.k <= 0) reject("missing matrix m/n/k encoding");
            MatrixWork expected{model.m, model.n, model.k, model.input, model.accumulator};
            if (std::holds_alternative<std::monostate>(node.work)) node.work = expected;
            auto* work = std::get_if<MatrixWork>(&node.work);
            if (!work || work->m != expected.m || work->n != expected.n || work->k != expected.k ||
                work->input != expected.input || work->accumulator != expected.accumulator)
                reject("unsupported matrix shape or precision");
            node.matrix_m=model.m; node.matrix_n=model.n; node.matrix_k=model.k;
            node.cost_source=model.cost_source.empty() ? "lowered_instruction_profile" : model.cost_source;
            node.work_unit="flop";
        }
    } else if (model.operation == OpType::COMPUTE) {
        if (std::holds_alternative<std::monostate>(node.work))
            node.work = VectorWork{node.tile.element_count()};
        auto* work = std::get_if<VectorWork>(&node.work);
        if (!work) reject("vector instruction requires VectorWork");
        if (model.result_type) {
            if (work->result_type && work->result_type != model.result_type)
                reject("unsupported conversion result type");
            work->result_type = model.result_type;
        }
        if (work->conversion_pack < 0 || (work->conversion_pack &&
            (!work->result_type || work->elements % work->conversion_pack != 0)))
            reject("invalid per-lane conversion pack");
        if (work->result_type && (node.op == "ppu15.cast" || node.op == "ppu15.cast_bf16")) {
            auto timing = conversions.find({node.data_type, *work->result_type, work->conversion_pack});
            if (timing != conversions.end()) {
                const auto& override = timing->second;
                if (!work_rate_pipelines.count(override.pipeline) || override.elements_per_cycle <= 0 ||
                    override.tail_cycles < 0 || (!node.pipeline_type.empty() && node.pipeline_type != override.pipeline))
                    reject("invalid conversion component timing");
                node.execution_pipeline = override.pipeline;
                node.service_elements_per_cycle = override.elements_per_cycle;
                node.service_tail_cycles = override.tail_cycles;
            }
        }
        if (work->elements <= 0 || work->elements > node.tile.element_count()) reject("invalid vector elements");
        int axis = work->reduction_axis;
        if (axis < -1 || axis >= node.tile.ndims) reject("invalid reduction_axis");
        if ((axis == -1 && work->reduction_length != 0) ||
            (axis >= 0 && (work->reduction_length <= 0 || work->reduction_length > node.tile.dim(axis) ||
                           work->reduction_length > work->elements))) reject("invalid reduction_length");
        if (!compute_costs.empty() && work_rate) {
            auto op = node.op.substr(node.op.find('.')+1);
            if (op == "cast_bf16") op="cast";
            auto input=element_type_name(node.data_type), output=element_type_name(work->result_type.value_or(node.data_type));
            const ComputeCost* cost=nullptr;
            for (const auto& src : {input,std::string("*")}) {
                for (const auto& dst : {output,std::string("*")}) {
                    for (int pack : {work->conversion_pack,0}) {
                        auto entry=compute_costs.find({op,src,dst,pack});
                        if (entry != compute_costs.end()) { cost=&entry->second; break; }
                    }
                    if (cost) break;
                }
                if (cost) break;
            }
            if (!cost) reject("missing compute cost for " + input + " -> " + output);
            if (cost->rate<=0 || cost->granularity<=0 || cost->lowered_granularity<=0 || cost->tail<0 ||
                !work_rate_pipelines.count(cost->pipeline)) reject("invalid compute cost");
            if (!node.pipeline_type.empty() && node.pipeline_type != cost->pipeline) reject("cost pipeline mismatch");
            node.execution_pipeline=cost->pipeline;
            node.service_elements_per_cycle=cost->rate;
            node.service_tail_cycles=cost->tail;
            node.execution_granularity=work->lowered ? cost->lowered_granularity : cost->granularity;
            node.cost_source=cost->source;
            node.work_unit=cost->unit; node.flops_per_element=cost->flops;
        }
        std::int64_t valid=0, executed=0;
        std::map<int,std::int64_t> groups;
        if (!work->execution_groups.empty() && work->execution_groups.size()!=work->execution_ranges.size())
            reject("execution group count does not match ranges");
        auto add_range=[&](int group,int extent) {
            if (extent <= 0) reject("nonpositive vector execution range");
            if (group < 0) reject("negative vector execution group");
            valid+=extent;
            groups[group]+=extent;
        };
        if (work->execution_ranges.empty()) add_range(0,work->elements);
        else for (size_t i=0;i<work->execution_ranges.size();++i)
            add_range(work->execution_groups.empty() ? static_cast<int>(i) : work->execution_groups[i],work->execution_ranges[i]);
        for (const auto& [group,extent] : groups)
            executed+=(1+(extent-1)/node.execution_granularity)*node.execution_granularity;
        if (valid != work->elements || executed > std::numeric_limits<int>::max()) reject("invalid vector execution ranges");
        node.execution_elements=static_cast<int>(executed);
    } else if ((model.operation >= OpType::LD_SRAM2REG && model.operation <= OpType::CP_SRAM2TMEM) ||
               model.operation == OpType::TCGEN05_LD || model.operation == OpType::TCGEN05_ST) {
        if (std::holds_alternative<std::monostate>(node.work)) node.work = TransferWork{model.operation};
        auto* work = std::get_if<TransferWork>(&node.work);
        if (!work || work->path != model.operation) reject("unsupported transfer endpoints");
        if (node.data_type == DataType::FP4_E2M1) reject("packed FP4 transfer must use physical bytes");
        int bytes = node.element_size_bytes();
        bool has_stride = false, missing_stride = false;
        for (int d = 0; d < node.tile.ndims; ++d) {
            int extent = node.tile.dim(d);
            auto offset = node.tile.off(d);
            if (offset < 0 || extent <= 0 || offset > std::numeric_limits<std::int64_t>::max() - (extent - 1) ||
                node.matrix_strides[d] < 0) reject("invalid transfer offset, extent or stride");
            if (bytes > std::numeric_limits<int>::max() / extent) reject("transfer byte count exceeds model range");
            bytes *= extent;
            has_stride |= node.matrix_strides[d] > 0;
            missing_stride |= node.matrix_strides[d] == 0;
        }
        if (has_stride && missing_stride) reject("incomplete transfer strides");
        if (node.matrix_leading_dim < 0) reject("invalid transfer leading dimension");
    } else if (!std::holds_alternative<std::monostate>(node.work)) {
        reject("unexpected work descriptor for control instruction");
    }
    node.lanes = 32;
    node.banks = 32;
    node.bank_bytes = 4;
    node.direct_to_last_level = false;
    node.bypass_kvd = false;
    node.coalesce_copy_command = false;
    node.charge_global_payload_bytes = charge_global_payload_bytes;
    node.segment_bytes = node.memory_coalesce_bytes;
    node.access_bytes = node.memory_access_granularity_bytes;
    auto path_it = paths.find(model.operation);
    if (path_it != paths.end()) {
        const auto& path = path_it->second;
        if (path.lanes <= 0 || path.bank_count <= 0 || path.bank_width_bytes <= 0 ||
            path.access_bytes <= 0 || path.segment_bytes < 0) reject("invalid access geometry");
        node.lanes = path.lanes;
        node.banks = path.bank_count;
        node.bank_bytes = path.bank_width_bytes;
        node.access_bytes = path.access_bytes;
        node.segment_bytes = path.segment_bytes;
        node.direct_to_last_level = path.direct_to_last_level;
        node.bypass_kvd = path.bypass_kvd;
        node.coalesce_copy_command = path.coalesce_copy_command;
        if (path.indexed_write_bank_model && model.operation == OpType::ST_REG2SRAM) {
            node.count_distinct_bank_words = true;
            if (!node.lane_offsets.empty())
                node.tsm_elements_per_lane = node.tile.element_count() / node.lane_offsets.size();
        }
    }
    if (!node.lane_offsets.empty()) {
        int active = static_cast<int>(node.lane_offsets.size());
        if (!std::holds_alternative<TransferWork>(node.work) ||
            active > node.lanes || node.tile.element_count() % active != 0)
            reject("invalid vectorized warp access");
        int width = node.tile.element_count() / active;
        if (!node.tsm_elements_per_lane) node.access_bytes = width * node.element_size_bytes();
        else if (node.tsm_elements_per_lane != width) reject("inconsistent vector read payload");
    }
    if (!node.fragment_offsets.empty() &&
        (node.lanes != 32 || node.fragment_offsets.size() != static_cast<size_t>(node.tile.element_count()) ||
         node.tile.element_count() != 512 / node.element_size_bytes() || node.op_type != OpType::LD_SRAM2REG ||
         (node.data_type != DataType::BF16 && node.data_type != DataType::FP16 && node.data_type != DataType::TF32 && node.data_type != DataType::FP8) || !node.lane_offsets.empty() ||
         node.tsm_elements_per_lane != 16 / node.element_size_bytes()))
        reject("invalid x4 fragment access geometry");
    if (node.tsm_elements_per_lane && node.tile.element_count() > std::numeric_limits<int>::max() / node.element_size_bytes())
        reject("TSM read payload exceeds supported byte count");
    if (std::holds_alternative<TransferWork>(node.work)) transfer_end_byte(node);
    if (node.op == "ppu15.cp_async") {
        // .ca retains KVD; .cg bypasses it. Both traverse CE L2 and LLC.
        node.bypass_kvd = node.access_bytes == 16;
        node.coalesce_copy_command = true;
        node.cost_source = "cp_async_copy_command_resource_assumption";
    }
    if (node.op == "ppu15.atomic_add") {
        if (atomic_elements_per_cycle <= 0 || atomic_source.empty()) reject("missing atomic service assumption");
        node.atomic_add = true;
        node.direct_to_last_level = true;
        node.atomic_elements_per_cycle = atomic_elements_per_cycle;
        node.atomic_tail_cycles = atomic_tail_cycles;
        node.cost_source = atomic_source;
    }
}
} // namespace GTSim
