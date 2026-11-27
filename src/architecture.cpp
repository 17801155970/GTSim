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

void Architecture::bind(DAGNode& node) const {
    auto reject = [&](const std::string& reason) {
        throw std::invalid_argument(name + ": node " + std::to_string(node.id) + " (" +
                                    node.name + ", " + node.op + "): " + reason);
    };
    auto found = instructions.find(node.op);
    if (found == instructions.end()) reject("unsupported instruction or access path");
    const auto& model = found->second;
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
        if (model.m <= 0 || model.n <= 0 || model.k <= 0) reject("missing matrix m/n/k encoding");
        MatrixWork expected{model.m, model.n, model.k, model.input, model.accumulator};
        if (std::holds_alternative<std::monostate>(node.work)) node.work = expected;
        auto* work = std::get_if<MatrixWork>(&node.work);
        if (!work || work->m != expected.m || work->n != expected.n || work->k != expected.k ||
            work->input != expected.input || work->accumulator != expected.accumulator)
            reject("unsupported matrix shape or precision");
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
        if (work->result_type) {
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
         (node.data_type != DataType::BF16 && node.data_type != DataType::FP8) || !node.lane_offsets.empty() ||
         node.tsm_elements_per_lane != 16 / node.element_size_bytes()))
        reject("invalid x4 fragment access geometry");
    if (node.tsm_elements_per_lane && node.tile.element_count() > std::numeric_limits<int>::max() / node.element_size_bytes())
        reject("TSM read payload exceeds supported byte count");
    if (std::holds_alternative<TransferWork>(node.work)) transfer_end_byte(node);
}
} // namespace GTSim
