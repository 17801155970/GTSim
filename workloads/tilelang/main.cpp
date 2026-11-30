#include "device_profile.h"
#include "ppu15_isa.h"
#include "cta_template.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <set>
#include <string_view>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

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

DataType element_type(std::istream& in) {
    std::string dtype;
    in >> dtype;
    return parse_element_type(dtype);
}

void write_subops(std::ostream& out, const SharedArray<int>& values) {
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

void bind_work(std::istream& in, DAGNode& node, bool typed, bool decoded, bool v5, int shared, std::string& detail) {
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
        } else if (tag == "copy_lanes" && copy) {
            int count = number(in, 1);
            if (count != static_cast<int>(node.lane_offsets.size()))
                throw std::invalid_argument("async copy destination/source lane count mismatch");
            for (int i=0; i<count; ++i) transfer->shared_destination_lanes.push_back(offset(in));
        } else if (tag == "convert" && cast) {
            vector->result_type = element_type(in);
            if (v5) vector->conversion_pack = number(in);
        } else if (tag == "vector" && vector && v5) {
            vector->result_type = element_type(in);
            vector->conversion_pack = number(in);
            int lowered = number(in);
            if (lowered > 1) throw std::invalid_argument("invalid vector execution scope");
            vector->lowered = lowered;
            int ranges = number(in);
            if (ranges > vector->elements) throw std::invalid_argument("too many vector execution ranges");
            for (int i=0;i<ranges;++i) vector->execution_ranges.push_back(number(in,1));
            int groups=number(in);
            if (groups && groups!=ranges) throw std::invalid_argument("execution group count does not match ranges");
            for (int i=0;i<groups;++i) vector->execution_groups.push_back(number(in));
        } else if ((tag == "matrix" || tag == "matrix_tile") && matrix) {
            matrix->logical_tile = tag == "matrix_tile";
            const int minimum = matrix->logical_tile ? 0 : 1;
            matrix->m = number(in, minimum); matrix->n = number(in, minimum); matrix->k = number(in, minimum);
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
        vector->result_type = parse_element_type(field);
    }
    if (decoded && matrix && !matrix->logical_tile && (node.tile.r != matrix->m || node.tile.c != matrix->n))
        throw std::invalid_argument("MMA tile disagrees with instruction shape");
    if (decoded && transfer) {
        auto capacity = static_cast<std::uint64_t>(shared);
        bool outside = (transfer->path == OpType::LD_SRAM2REG || transfer->path == OpType::ST_REG2SRAM)
                       && transfer_end_byte(node) > capacity;
        if (auto dst = transfer->shared_destination_byte) {
            int size = node.element_size_bytes();
            outside = *dst > capacity || *dst % size || std::uint64_t(node.tile.element_count()) * size > capacity - *dst;
        }
        if (!transfer->shared_destination_lanes.empty()) {
            auto width = std::uint64_t(node.tile.element_count()) * node.element_size_bytes() / transfer->shared_destination_lanes.size();
            for (auto dst : transfer->shared_destination_lanes)
                outside |= dst > capacity || width > capacity-dst || dst % node.element_size_bytes();
        }
        if (outside) throw std::invalid_argument("access outside block TSM at node " + std::to_string(node.id));
    }
}

std::int64_t round_allocation(std::int64_t bytes, int granularity) {
    if (!granularity || bytes % granularity == 0) return bytes;
    int pad = granularity - bytes % granularity;
    if (bytes > std::numeric_limits<std::int64_t>::max() - pad)
        throw std::invalid_argument("estimated register allocation overflows");
    return bytes + pad;
}

std::int64_t estimate_register_allocation(const SimulatorConfig& cfg, int warps, int peak) {
    const auto thread_bytes = round_allocation(peak, cfg.register_estimate_word_bytes);
    const auto warp_bytes = round_allocation(32 * thread_bytes, cfg.register_estimate_warp_granularity_bytes);
    if (warp_bytes > std::numeric_limits<std::int64_t>::max() / warps)
        throw std::invalid_argument("estimated register allocation overflows");
    return round_allocation(warp_bytes * warps, cfg.register_estimate_block_granularity_bytes);
}

int load(std::istream& in, DAG& dag, const SimulatorConfig& cfg, std::vector<std::string>& details) {
    std::string tag;
    in >> tag;
    const bool legacy = tag == "GTSIM_PPU15_DAG_V1";
    const bool compact = tag == "GTSIM_PPU15_DAG_V7" || tag == "GTSIM_PPU15_DAG_V8";
    const bool v6 = tag == "GTSIM_PPU15_DAG_V6" || tag == "GTSIM_PPU15_DAG_V8";
    const bool v5 = compact || v6 || tag == "GTSIM_PPU15_DAG_V5";
    const bool typed = v5 || tag == "GTSIM_PPU15_DAG_V4";
    const bool decoded = typed || tag == "GTSIM_PPU15_DAG_V3";
    if (!legacy && !decoded && tag != "GTSIM_PPU15_DAG_V2")
        throw std::invalid_argument("expected a PPU15 DAG from gtsim_tilelang.py");
    int blocks = number(in, 1), warps = number(in, 1), shared = number(in);
    int registers = legacy ? cfg.gemm_register_bytes_per_block : number(in, -1);
    std::string register_source = registers < 0 || legacy ? "unknown" : "explicit", spills = "unknown";
    int granularity = 0;
    if (v5) {
        in >> register_source;
        granularity = number(in);
        in >> spills;
        const bool estimated = register_source == "estimated";
        if (v6 != estimated ||
            (!estimated && register_source != "unknown" && register_source != "explicit" && register_source != "backend") ||
            (registers < 0) != (estimated || register_source == "unknown") ||
            (granularity && (register_source != "backend" || registers % granularity != 0)) ||
            (spills != "unknown" && spills != "none" && spills != "trace"))
            throw std::invalid_argument("invalid register or spill provenance");
    }
    std::uint64_t spill_store_bytes = 0, spill_reload_bytes = 0;
    bool matrix_kernel = false;
    ArrayPool<int> fragment_arrays;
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
            auto expected_type = op == "tsm_fragment_load" ? dtype : DataType::FP8;
            int elements = 512 / bytes_per_element(expected_type);
            if (lanes || rows * cols != elements || dtype != expected_type)
                throw std::invalid_argument("invalid x4 fragment payload or precision");
            node->tsm_elements_per_lane = elements / 32;
            std::vector<int> offsets;
            offsets.reserve(elements);
            for (int i = 0; i < elements; ++i) offsets.push_back(number(in));
            node->fragment_offsets = fragment_arrays.get(std::move(offsets));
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
        bind_work(in, *node, typed, decoded, v5, shared, detail);
        if (op == "spill_store" || op == "spill_reload") {
            if (!v5 || spills != "trace" || dtype != DataType::UINT8 || !lanes)
                throw std::invalid_argument("spill operations require a V5 trace and lane byte addresses");
            (op == "spill_store" ? spill_store_bytes : spill_reload_bytes) += rows * cols;
        }
        details.push_back(std::move(detail));
        dag.add_node(node.release());
    }
    if (compact) {
        if (tag != "instances" || spills == "trace") throw std::invalid_argument("invalid CTA template body");
        expand_cta_template(in, dag, blocks, details);
        in >> tag;
    }
    if (tag != "end" || number(in, decoded ? 0 : 1) != static_cast<int>(dag.nodes.size()))
        throw std::invalid_argument("incomplete DAG");
    int peak = -1;
    if (v6) {
        if (!(in >> tag) || tag != "register_peak")
            throw std::invalid_argument("missing V6 register pressure estimate");
        peak = number(in);
    }
    if (in >> tag) throw std::invalid_argument("unexpected trailing DAG data");
    if (spills == "trace" && !(spill_store_bytes || spill_reload_bytes))
        throw std::invalid_argument("spill trace contains no operations");
    const auto& capacity = cfg.architecture.capacity;
    const auto rounded = peak >= 0 ? estimate_register_allocation(cfg, warps, peak) : 0;
    if (peak >= 0)
        registers = static_cast<int>(std::min<std::int64_t>(rounded, capacity.register_bytes));
    if (registers < 0) registers = matrix_kernel ? cfg.gemm_register_bytes_per_block : 0;
    for (int b = 0; b < blocks; ++b)
        dag.block_resources[b] = {warps, registers, shared};
    std::cout << "Modeled register bytes/block: " << registers << '\n';
    std::cout << "Register allocation source: " << register_source;
    if (register_source == "unknown")
        std::cout << (legacy || matrix_kernel ? " (profile matrix fallback)" : " (register constraint omitted)");
    std::cout << ", allocation granularity bytes: ";
    if (granularity) std::cout << granularity;
    else std::cout << "unknown";
    auto limit = [](int bytes, int need) { return need ? std::to_string(bytes / need) : "unconstrained"; };
    std::cout << '\n' << "Modeled resident block limits (registers / TSM / warps / blocks): "
              << limit(capacity.register_bytes, registers) << " / " << limit(capacity.shared_bytes, shared)
              << " / " << capacity.warps / warps << " / " << cfg.max_concurrent_blocks_per_sm;
    if (peak >= 0)
        std::cout << '\n' << "Register estimate logical bytes/thread: " << peak << '\n'
                  << "Register estimate word bytes: " << cfg.register_estimate_word_bytes << '\n'
                  << "Register estimate warp granularity bytes: " << cfg.register_estimate_warp_granularity_bytes << '\n'
                  << "Register estimate block granularity bytes: " << cfg.register_estimate_block_granularity_bytes << '\n'
                  << "Register estimate rounded bytes/block: " << rounded << '\n'
                  << "Register estimate effective bytes/block: " << registers << '\n'
                  << "Register estimate CU capacity bytes: " << capacity.register_bytes << '\n'
                  << "Register estimate cap reason: "
                  << (rounded > capacity.register_bytes ? "exceeds_cu_capacity" : "none");
    std::cout << '\n' << "Backend spill coverage: " << spills << '\n';
    if (spills != "unknown")
        std::cout << "Spill store/reload logical bytes: " << spill_store_bytes << '/' << spill_reload_bytes << '\n';
    return blocks;
}

std::set<int> block_filter(std::string_view list, int blocks) {
    std::set<int> result;
    do {
        auto comma = list.find(',');
        auto item = list.substr(0, comma);
        int block;
        auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), block);
        if (error != std::errc{} || end != item.data() + item.size() || block < 0 || block >= blocks)
            throw std::invalid_argument("invalid block ID in --timeline-blocks");
        result.insert(block);
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1);
    } while (true);
    return result;
}

void write_residency(std::ostream& out, const Simulator& simulator) {
    out << "cu\tcycle\tblock\tevent\tresident_blocks\tused_warps\tused_register_bytes\tused_shared_bytes\n";
    for (auto* cu : simulator.simulated_gpu->sms)
        for (const auto& event : cu->residency)
            out << cu->sm_id << '\t' << event.cycle << '\t' << event.block << '\t'
                << (event.admitted ? "admit" : "retire") << '\t' << event.resident_blocks << '\t'
                << event.used.warps << '\t' << event.used.register_bytes << '\t' << event.used.shared_bytes << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string_view, std::string_view> options;
        for (int i = 1; i < argc; i += 2) {
            std::string_view name(argv[i]);
            if (i + 1 == argc || (name != "--timeline" && name != "--timeline-blocks" && name != "--residency" && name != "--fabric-trace" && name != "--perf-report" && name != "--retry-mode") ||
                !options.emplace(name, argv[i + 1]).second)
                throw std::invalid_argument("usage: gtsim_ir [--timeline file.tsv [--timeline-blocks IDS]] [--residency file.tsv] [--fabric-trace file.tsv] [--perf-report file.json] [--retry-mode grouped|scan] < kernel.dag");
        }
        if (options.count("--timeline-blocks") && !options.count("--timeline"))
            throw std::invalid_argument("--timeline-blocks requires --timeline");
        if (options.count("--retry-mode") && options.at("--retry-mode") != "grouped" && options.at("--retry-mode") != "scan")
            throw std::invalid_argument("--retry-mode must be grouped or scan");
        std::ios::sync_with_stdio(false);
        using Clock = std::chrono::steady_clock;
        const bool measure = options.count("--perf-report") != 0;
        auto now = [&]() { return measure ? Clock::now() : Clock::time_point{}; };
        const auto begin = now();
        DAG dag;
        auto config = load_device_profile(DeviceArch::PPU15);
        config.workload_type = WorkloadType::PPU_DEVICE_IR;
        config.silence_mode = true;
        std::vector<std::string> details;
        const auto blocks = load(std::cin, dag, config, details);
        const auto parsed = now();
        auto filter = options.count("--timeline-blocks") ? block_filter(options.at("--timeline-blocks"), blocks) : std::set<int>{};
        Simulator simulator(&dag, config, options.count("--residency") != 0);
        for (auto* cu : simulator.simulated_gpu->sms)
            for (auto* sp : cu->sps)
                sp->group_memory_retries = !options.count("--retry-mode") || options.at("--retry-mode") == "grouped";
        if (options.count("--fabric-trace")) {
            if (!simulator.simulated_gpu->l2->fabric) throw std::invalid_argument("--fabric-trace requires ce_equal fabric");
            simulator.simulated_gpu->l2->fabric->trace_enabled = true;
        }
        const auto initialized = now();
        RunWallTimes run_wall;
        if (!simulator.run(100000000, true, measure ? &run_wall : nullptr)) return 1;
        const auto simulated = now();
        if (options.count("--fabric-trace")) {
            std::ofstream out{std::string(options.at("--fabric-trace"))};
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "cycle\tce\tread_demand_capped\twrite_demand_capped\tread_bytes\twrite_bytes\tblocked\n" << std::setprecision(12);
            for (const auto& s : simulator.simulated_gpu->l2->fabric->trace)
                out << s.cycle << '\t' << s.endpoint << '\t' << s.read_demand << '\t' << s.write_demand
                    << '\t' << s.read_bytes << '\t' << s.write_bytes << '\t' << s.blocked << '\n';
            out.close();
        }
        if (options.count("--residency")) {
            std::ofstream out{std::string(options.at("--residency"))};
            out.exceptions(std::ios::failbit | std::ios::badbit);
            write_residency(out, simulator);
            out.close();
        }
        if (options.count("--timeline")) {
            std::ofstream out{std::string(options.at("--timeline"))};
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "id\tblock\twarp\top\tissue\toperands_read\tend\tdetail\tissue_release"
                   "\ttsm_subop_bytes\ttsm_bank_penalties\tcu\tfu_instance\tbatches_or_copy_transactions"
                   "\tcomponent\tfu_service_cycles\tcompute_dtype\tresult_dtype\tvalid_elements\texecution_elements"
                   "\tgrain\trate\ttail\tmatrix_quanta\tcost_source\twork_unit"
                   "\tissue_interval\tresult_latency\tread_latency\n";
            out << std::setprecision(12);
            for (auto* n : dag.nodes) {
                if (!filter.empty() && !filter.count(n->thread_block_id)) continue;
                out << n->id << '\t' << n->thread_block_id << '\t' << n->warp_id << '\t' << n->op
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::CommandAccepted)]
                    << '\t' << n->event_cycles[static_cast<int>(NodeEvent::OperandsRead)] << '\t' << n->end
                    << '\t' << details[n->id] << '\t' << n->issue_release_cycle << '\t';
                write_subops(out, n->sram_subop_bytes);
                out << '\t';
                write_subops(out, n->sram_bank_penalties);
                out << '\t' << n->sm_id << '\t' << n->first_fu_instance << '\t' << n->total_transactions << '\t'
                    << n->execution_pipeline << '\t' << n->fu_service_cycles << '\t' << element_type_name(n->data_type);
                const auto* v=std::get_if<VectorWork>(&n->work);
                out << '\t' << element_type_name(v ? v->result_type.value_or(n->data_type) : n->data_type)
                    << '\t' << (v ? v->elements : 0) << '\t' << n->execution_elements << '\t' << n->execution_granularity
                    << '\t' << n->service_elements_per_cycle << '\t' << n->service_tail_cycles
                    << '\t' << n->matrix_quanta << '\t' << n->cost_source << '\t' << n->work_unit
                    << '\t' << n->issue_interval << '\t' << n->result_latency << '\t' << n->read_latency << '\n';
            }
            out.close();
        }
        if (measure) {
            const auto written = now();
            auto seconds = [](auto duration) { return std::chrono::duration<double>(duration).count(); };
            std::ofstream out{std::string(options.at("--perf-report"))};
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << std::setprecision(12) << "{\"schema\":1,\"wall_seconds\":{\"profile_and_dsl_parse\":"
                << seconds(parsed - begin) << ",\"initialization\":" << seconds(initialized - parsed)
                << ",\"simulation_loop\":" << run_wall.simulation_loop
                << ",\"console_output\":" << run_wall.console_output
                << ",\"trace_output\":" << seconds(written - simulated)
                << "},\"peak_rss_bytes\":";
#if defined(__unix__) || defined(__APPLE__)
            rusage usage{};
            if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
                out << usage.ru_maxrss;
#else
                out << static_cast<long long>(usage.ru_maxrss) * 1024;
#endif
            } else out << "null";
#else
            out << "null";
#endif
            RetryStatistics retries;
            for (auto* cu : simulator.simulated_gpu->sms) for (auto* sp : cu->sps)
                for (const auto* queue : {&sp->retry_queue_sram, &sp->retry_queue_l2}) {
                    const auto& sample = queue->statistics;
                    retries.eligible += sample.eligible;
                    retries.attempted += sample.attempted;
                    retries.accepted += sample.accepted;
                    retries.capacity_skipped += sample.capacity_skipped;
                    retries.issue_limit_skipped += sample.issue_limit_skipped;
                    retries.peak_pending = std::max(retries.peak_pending, sample.peak_pending);
                }
            out << ",\"memory_retries\":{\"eligible\":" << retries.eligible
                << ",\"attempted\":" << retries.attempted << ",\"accepted\":" << retries.accepted
                << ",\"capacity_skipped\":" << retries.capacity_skipped
                << ",\"issue_limit_skipped\":" << retries.issue_limit_skipped
                << ",\"max_queue_peak_pending\":" << retries.peak_pending << "}}\n";
            out.close();
        }
    } catch (const std::exception& e) {
        std::cerr << "gtsim_ir: " << e.what() << '\n';
        return 1;
    }
}
