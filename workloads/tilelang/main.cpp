#include "device_profile.h"
#include "ppu15_isa.h"
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

using namespace GTSim;

namespace {
int number(std::istream& in, int min = 0) {
    int value;
    if (!(in >> value) || value < min) throw std::invalid_argument("invalid integer in DAG stream");
    return value;
}

DataType element_type(std::istream& in) {
    std::string dtype;
    in >> dtype;
    if (dtype == "bfloat16") return DataType::BF16;
    if (dtype == "float16") return DataType::FP16;
    if (dtype == "float32") return DataType::FP32;
    throw std::invalid_argument("unsupported DAG element type: " + dtype);
}

void write_subops(std::ostream& out, const std::vector<int>& values) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
}

void load(std::istream& in, DAG& dag, const SimulatorConfig& cfg, std::vector<std::string>& details) {
    std::string tag;
    in >> tag;
    const bool legacy = tag == "GTSIM_PPU15_DAG_V1";
    const bool decoded = tag == "GTSIM_PPU15_DAG_V3";
    if (!legacy && !decoded && tag != "GTSIM_PPU15_DAG_V2")
        throw std::invalid_argument("expected a PPU15 DAG from gtsim_tilelang.py");
    int blocks = number(in, 1), warps = number(in, 1), shared = number(in);
    int registers = legacy ? cfg.gemm_register_bytes_per_block : number(in, -1);
    bool matrix_kernel = false;
    while (in >> tag && tag == "node") {
        int id = number(in), block = number(in), warp = number(in);
        std::string op;
        in >> op;
        auto dtype = legacy ? DataType::BF16 : element_type(in);
        if (id != static_cast<int>(dag.nodes.size()) || block >= blocks || warp >= warps)
            throw std::invalid_argument("invalid node ID or placement");
        int tensor = number(in), row = number(in), col = number(in);
        int rows = number(in, 1), cols = number(in, 1), stride = number(in);
        if (rows > std::numeric_limits<int>::max() / cols) throw std::invalid_argument("tile too large");
        auto mnemonic = op == "mma" ? std::string(ppu15::Bf16Mma::mnemonic) : "ppu15." + op;
        auto entry = cfg.architecture.instructions.find(mnemonic);
        if (entry == cfg.architecture.instructions.end())
            throw std::invalid_argument("unmodeled DAG operation: " + mnemonic);
        const auto& model = entry->second;
        OperationWork work;
        if (model.operation == OpType::MMA) {
            matrix_kernel = true;
            work = MatrixWork{model.m, model.n, model.k, model.input, model.accumulator,
                              legacy ? 0 : -1, legacy ? 1 : -1};
            if (legacy) dtype = model.accumulator;
        } else if (model.operation == OpType::COMPUTE) {
            work = VectorWork{rows * cols};
            if (legacy) dtype = DataType::FP32;
        } else if (model.operation != OpType::BARRIER) {
            work = TransferWork{model.operation};
        }
        auto node = std::make_unique<DAGNode>(id, op + "_" + std::to_string(id), mnemonic,
            work, warp, Tile(row, col, rows, cols), dtype);
        node->thread_block_id = block;
        node->matrix_id = tensor;
        node->matrix_leading_dim = stride;
        node->count_distinct_bank_words = decoded && model.operation == OpType::LD_SRAM2REG;
        if (!decoded && op == "tsm_fragment_load") node->layout = Layout::Swizzled;
        int lanes = number(in);
        if (lanes > 32 || (legacy && lanes != 0 && lanes != 32)) throw std::invalid_argument("invalid lane count");
        for (int lane = 0; lane < lanes; ++lane) node->lane_offsets.push_back(number(in));
        if (decoded && op == "tsm_fragment_load") {
            if (lanes || rows * cols != 256 || dtype != DataType::BF16)
                throw std::invalid_argument("expected a BF16 x4 fragment");
            for (int i = 0; i < 256; ++i) {
                int elem = number(in);
                if (elem >= shared / 2)
                    throw std::invalid_argument("fragment element outside block TSM at node " + std::to_string(id));
                node->fragment_offsets.push_back(elem);
            }
        }
        for (int count = number(in); count > 0; --count) {
            char event;
            in >> event;
            int from = number(in);
            if (from >= id || dag.nodes[from]->thread_block_id != block)
                throw std::invalid_argument("expected a preceding node of this block");
            switch (event) {
                case 'D': node->depends_on.push_back(from); break;
                case 'I': node->issue_depends_on.push_back(from); break;
                case 'A': dag.add_event_dependency(from, NodeEvent::CommandAccepted, id); break;
                case 'R': dag.add_event_dependency(from, NodeEvent::OperandsRead, id); break;
                default: throw std::invalid_argument("invalid dependency type");
            }
        }
        std::string detail;
        if (!(in >> detail)) throw std::invalid_argument("missing node detail");
        details.push_back(std::move(detail));
        dag.add_node(node.release());
    }
    if (tag != "end" || number(in, 1) != static_cast<int>(dag.nodes.size()) || (in >> tag))
        throw std::invalid_argument("incomplete DAG or unexpected trailing data");
    if (registers < 0) registers = matrix_kernel ? cfg.gemm_register_bytes_per_block : 0;
    for (int b = 0; b < blocks; ++b)
        dag.block_resources[b] = {warps, registers, shared};
    std::cout << "Modeled register bytes/block: " << registers << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1 && !(argc == 3 && std::string(argv[1]) == "--timeline"))
            throw std::invalid_argument("usage: gtsim_ir [--timeline file.tsv] < kernel.dag");
        DAG dag;
        auto config = load_device_profile(DeviceArch::PPU15);
        config.workload_type = WorkloadType::PPU_DEVICE_IR;
        config.silence_mode = true;
        std::vector<std::string> details;
        load(std::cin, dag, config, details);
        Simulator simulator(&dag, config);
        if (!simulator.run(100000000, true)) return 1;
        if (argc == 3) {
            std::ofstream out(argv[2]);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "id\tblock\twarp\top\tissue\toperands_read\tend\tdetail\tissue_release"
                   "\ttsm_subop_bytes\ttsm_bank_penalties\n";
            for (auto* n : dag.nodes) {
                out << n->id << '\t' << n->thread_block_id << '\t' << n->warp_id << '\t' << n->op
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::CommandAccepted)]
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::OperandsRead)] << '\t' << n->end
                    << '\t' << details[n->id] << '\t' << n->issue_release_cycle << '\t';
                std::vector<int> bytes, penalties;
                if (n->op_type == OpType::LD_SRAM2REG)
                    compute_sram_subops(*n, get_access_granularity_bytes(*n), &bytes, &penalties);
                write_subops(out, bytes);
                out << '\t';
                write_subops(out, penalties);
                out << '\n';
            }
            out.close();
        }
    } catch (const std::exception& e) {
        std::cerr << "gtsim_ir: " << e.what() << '\n';
        return 1;
    }
}
