#include "device_profile.h"
#include "ppu15_isa.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string_view>

using namespace GTSim;

namespace {
int number(std::istream& in, int min = 0) {
    int value;
    if (!(in >> value) || value < min) throw std::invalid_argument("invalid integer in DAG stream");
    return value;
}

std::int64_t offset(std::istream& in) {
    std::int64_t value;
    if (!(in >> value) || value < 0) throw std::invalid_argument("invalid transfer offset in DAG stream");
    return value;
}

DataType element_type(const std::string& dtype) {
    if (dtype == "bfloat16") return DataType::BF16;
    if (dtype == "float16") return DataType::FP16;
    if (dtype == "float32") return DataType::FP32;
    if (dtype == "float8_e4m3") return DataType::FP8;
    if (dtype == "float8_e8m0fnu") return DataType::FP8_E8M0;
    if (dtype == "float4_e2m1fn") return DataType::FP4_E2M1;
    if (dtype == "bool") return DataType::BOOL;
    if (dtype == "int8") return DataType::INT8;
    if (dtype == "uint8") return DataType::UINT8;
    if (dtype == "int16") return DataType::INT16;
    if (dtype == "uint16") return DataType::UINT16;
    if (dtype == "int32") return DataType::INT32;
    if (dtype == "uint32") return DataType::UINT32;
    if (dtype == "int64") return DataType::INT64;
    if (dtype == "uint64") return DataType::UINT64;
    throw std::invalid_argument("unsupported DAG element type: " + dtype);
}

DataType element_type(std::istream& in) {
    std::string dtype;
    in >> dtype;
    return element_type(dtype);
}

void write_subops(std::ostream& out, const std::vector<int>& values) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
}

std::string legacy_field(const std::string& detail, std::string_view key) {
    std::istringstream fields(detail);
    for (std::string field; std::getline(fields, field, ',');)
        if (field.size() > key.size() && field.compare(0, key.size(), key) == 0 && field[key.size()] == '=')
            return field.substr(key.size() + 1);
    return {};
}

void bind_work(std::istream& in, DAGNode& node, bool typed, bool decoded, int shared, std::string& detail) {
    std::string tag;
    if (typed) in >> tag;
    auto* transfer = std::get_if<TransferWork>(&node.work);
    auto* vector = std::get_if<VectorWork>(&node.work);
    auto* matrix = std::get_if<MatrixWork>(&node.work);
    const bool copy = transfer && transfer->path == OpType::CP_DRAM2SRAM_TMA;
    const bool cast = node.op == "ppu15.cast" || node.op == "ppu15.cast_bf16";
    if (typed) {
        if (tag == "copy" && copy) {
            transfer->shared_destination_byte = offset(in);
        } else if (tag == "convert" && cast) {
            vector->result_type = element_type(in);
        } else if (tag == "matrix" && matrix) {
            matrix->m = number(in, 1); matrix->n = number(in, 1); matrix->k = number(in, 1);
            matrix->input = element_type(in);
            matrix->accumulator = element_type(in);
        } else if (tag != "-" || copy || cast || matrix) {
            throw std::invalid_argument("missing or incompatible work descriptor for " + node.op);
        }
    }
    if (!(in >> detail)) throw std::invalid_argument("missing node detail");
    if (decoded && !typed && copy) {
        auto field = legacy_field(detail, "shared_byte");
        std::uint64_t value;
        auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
        if (error != std::errc{} || end != field.data() + field.size())
            throw std::invalid_argument("V3 async copy requires a shared_byte destination");
        transfer->shared_destination_byte = value;
    }
    if (decoded && !typed && cast) {
        auto field = legacy_field(detail, "to");
        if (field.empty() && node.op == "ppu15.cast_bf16") field = "bfloat16";
        vector->result_type = element_type(field);
    }
    if (decoded && matrix && (node.tile.r != matrix->m || node.tile.c != matrix->n))
        throw std::invalid_argument("MMA tile disagrees with instruction shape");
    if (decoded && transfer) {
        auto capacity = static_cast<std::uint64_t>(shared);
        bool outside = (transfer->path == OpType::LD_SRAM2REG || transfer->path == OpType::ST_REG2SRAM)
                       && transfer_end_byte(node) > capacity;
        if (auto dst = transfer->shared_destination_byte) {
            int size = node.element_size_bytes();
            outside = *dst > capacity || *dst % size || std::uint64_t(node.tile.element_count()) * size > capacity - *dst;
        }
        if (outside) throw std::invalid_argument("access outside block TSM at node " + std::to_string(node.id));
    }
}

void load(std::istream& in, DAG& dag, const SimulatorConfig& cfg, std::vector<std::string>& details) {
    std::string tag;
    in >> tag;
    const bool legacy = tag == "GTSIM_PPU15_DAG_V1";
    const bool typed = tag == "GTSIM_PPU15_DAG_V4";
    const bool decoded = typed || tag == "GTSIM_PPU15_DAG_V3";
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
        int tensor = number(in);
        auto row = offset(in), col = offset(in);
        int rows = number(in, 1), cols = number(in, 1);
        auto stride = offset(in);
        if (rows > std::numeric_limits<int>::max() / cols) throw std::invalid_argument("tile too large");
        auto mnemonic = op == "mma" ? std::string(ppu15::Bf16Mma::mnemonic) : "ppu15." + op;
        if (op == "mma_fp8") mnemonic = ppu15::Fp8Mma::mnemonic;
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
        for (int lane = 0; lane < lanes; ++lane) node->lane_offsets.push_back(offset(in));
        if (decoded && op == "shared_load" && lanes)
            node->tsm_elements_per_lane = rows * cols / lanes;
        if (decoded && (op == "tsm_fragment_load" || op == "tsm_fragment_load_fp8")) {
            auto expected_type = op == "tsm_fragment_load" ? DataType::BF16 : DataType::FP8;
            int elements = 512 / bytes_per_element(expected_type);
            if (lanes || rows * cols != elements || dtype != expected_type)
                throw std::invalid_argument("invalid x4 fragment payload or precision");
            node->tsm_elements_per_lane = elements / 32;
            for (int i = 0; i < elements; ++i) node->fragment_offsets.push_back(number(in));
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
        bind_work(in, *node, typed, decoded, shared, detail);
        details.push_back(std::move(detail));
        dag.add_node(node.release());
    }
    if (tag != "end" || number(in, decoded ? 0 : 1) != static_cast<int>(dag.nodes.size()) || (in >> tag))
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
        if (dag.nodes.empty()) {
            std::cout << "Total cycles: 0\nFinished: 0/0\n";
        } else {
            Simulator simulator(&dag, config);
            if (!simulator.run(100000000, true)) return 1;
        }
        if (argc == 3) {
            std::ofstream out(argv[2]);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "id\tblock\twarp\top\tissue\toperands_read\tend\tdetail\tissue_release"
                   "\ttsm_subop_bytes\ttsm_bank_penalties\tcu\tfu_instance\tbatches_or_copy_transactions\n";
            for (auto* n : dag.nodes) {
                out << n->id << '\t' << n->thread_block_id << '\t' << n->warp_id << '\t' << n->op
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::CommandAccepted)]
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::OperandsRead)] << '\t' << n->end
                    << '\t' << details[n->id] << '\t' << n->issue_release_cycle << '\t';
                write_subops(out, n->sram_subop_bytes);
                out << '\t';
                write_subops(out, n->sram_bank_penalties);
                out << '\t' << n->sm_id << '\t' << n->first_fu_instance << '\t' << n->total_transactions << '\n';
            }
            out.close();
        }
    } catch (const std::exception& e) {
        std::cerr << "gtsim_ir: " << e.what() << '\n';
        return 1;
    }
}
