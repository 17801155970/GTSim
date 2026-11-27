#include "device_profile.h"
#include "ppu15_isa.h"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace GTSim {
namespace fs = std::filesystem;
namespace {

template <typename Int>
Int integer(const std::string& value, Int minimum) {
    Int number = 0;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || number < minimum)
        throw std::invalid_argument("expected an integer >= " + std::to_string(minimum) + ", got '" + value + "'");
    return number;
}

fs::path executable_path() {
#if defined(_WIN32)
    std::wstring path(32768, L'\0');
    auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length && length < path.size()) return fs::path(path.substr(0, length));
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) == 0) return fs::canonical(path.c_str());
#elif defined(__linux__)
    std::error_code ec;
    return fs::read_symlink("/proc/self/exe", ec);
#endif
    return {};
}

fs::path profile_root() {
    if (const char* root = std::getenv("GTSIM_CONFIG_DIR"); root && *root)
        return fs::absolute(root);
    auto binary = executable_path();
    if (!binary.empty()) {
        auto installed = (binary.parent_path() / GTSIM_DATA_FROM_BIN).lexically_normal();
        if (fs::is_directory(installed)) return installed;
    }
    return GTSIM_SOURCE_CONFIGS;
}

std::string trim(const std::string& text) {
    auto first = text.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" :
           text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

class Settings {
    std::map<std::string,std::string> entries;
public:
    explicit Settings(const fs::path& path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("cannot open profile");
        std::string raw;
        int number = 0;
        while (std::getline(input, raw)) {
            ++number;
            auto line = trim(raw);
            if (line.empty() || line.front() == '#') continue;
            auto sep = line.find('=');
            if (sep == std::string::npos) throw std::invalid_argument("expected key=value on line " + std::to_string(number));
            auto key = trim(line.substr(0, sep));
            auto value = trim(line.substr(sep + 1));
            if (key.empty() || value.empty() || !entries.emplace(key,value).second)
                throw std::invalid_argument("empty or duplicate setting on line " + std::to_string(number));
        }
        if (input.bad()) throw std::runtime_error("failed to read profile");
    }
    std::string take(const std::string& key) {
        auto entry = entries.extract(key);
        if (entry.empty()) throw std::invalid_argument("missing setting " + key);
        return std::move(entry.mapped());
    }
    template <typename Int = int>
    Int count(const std::string& key, Int minimum = 1) {
        auto value = take(key);
        try { return integer(value, minimum); }
        catch (const std::invalid_argument& e) { throw std::invalid_argument(key + ": " + e.what()); }
    }
    bool contains(const std::string& key) const { return entries.count(key) != 0; }
    std::vector<std::string> keys_with_prefix(const std::string& prefix) const {
        std::vector<std::string> keys;
        for (auto it = entries.lower_bound(prefix); it != entries.end() &&
             it->first.compare(0, prefix.size(), prefix) == 0; ++it)
            keys.push_back(it->first);
        return keys;
    }
    double rate(const std::string& key) {
        auto value = take(key);
        size_t used = 0;
        double result;
        try { result = std::stod(value, &used); }
        catch (const std::exception&) { throw std::invalid_argument("invalid " + key + ": " + value); }
        if (used != value.size() || !std::isfinite(result) || result <= 0)
            throw std::invalid_argument("invalid " + key + ": " + value);
        return result;
    }
    void finish() const {
        if (!entries.empty()) throw std::invalid_argument("unknown setting " + entries.begin()->first);
    }
};

WriteMissPolicy write_policy(Settings& settings, const std::string& key) {
    auto policy = settings.take(key);
    if (policy == "allocate") return WriteMissPolicy::Allocate;
    if (policy == "forward") return WriteMissPolicy::Forward;
    if (policy == "write_through") return WriteMissPolicy::WriteThrough;
    if (policy == "allocate_written_bytes") return WriteMissPolicy::AllocateWrittenBytes;
    throw std::invalid_argument("unknown " + key + ": " + policy);
}

void configure_ppu15(SimulatorConfig& cfg, Settings& s) {
    auto& a = cfg.architecture;
    a.instructions.clear();
    a.local_write_miss = write_policy(s, "local_cache_write_miss");
    a.charge_global_payload_bytes = true;
    a.local_cache = {s.count("cus_per_local_cache"), s.count("local_cache_bytes"),
                     s.count("local_cache_bytes_per_cycle"), s.count("local_cache_write_bytes_per_cycle"),
                     s.count("local_cache_latency_cycles",0), s.count("local_cache_queue_depth")};
    if (s.contains("local_cache_fabric_read_bytes_per_cycle"))
        a.local_cache.fabric_read_bytes_per_cycle = s.count("local_cache_fabric_read_bytes_per_cycle", 0);
    if (s.contains("cus_per_kvd")) {
        auto& kvd = a.kvd_cache;
        kvd.cus_per_cache = s.count("cus_per_kvd", 0);
        auto setting = [&](const char* key, int minimum = 1) {
            return kvd.cus_per_cache || s.contains(key) ? s.count(key, minimum) : 0;
        };
        kvd.capacity_bytes = setting("kvd_bytes");
        kvd.read_write_bytes_per_cycle = setting("kvd_bytes_per_cycle");
        kvd.write_bytes_per_cycle = setting("kvd_write_bytes_per_cycle");
        kvd.latency_cycles = setting("kvd_latency_cycles", 0);
        kvd.queue_depth = setting("kvd_queue_depth");
    }
    a.paths[OpType::CP_DRAM2SRAM_TMA].bypass_kvd = true;
    a.pipelines["PPU-matrix"] = {1,1,0}; // explicit II/L per modeled fragment below
    a.fu_instances["PPU-matrix"] = s.count("matrix_instances_per_cu");
    // Legacy PPU profiles used a scheduler-private vector model. The configured
    // work rate now belongs to the whole CU.
    if (s.contains("vector_instances_per_cu")) s.count("vector_instances_per_cu");
    a.work_rate_pipelines = {"SIMD", "SFU"};
    a.fu_instances["CopyCommand"] = s.count("copy_command_instances_per_cu");
    InstructionModel matrix{OpType::MMA, "PPU-matrix"};
    matrix.m = ppu15::Bf16Mma::m;
    matrix.n = ppu15::Bf16Mma::n;
    matrix.k = ppu15::Bf16Mma::k;
    matrix.input = DataType::BF16;
    matrix.accumulator = DataType::FP32;
    matrix.types = {DataType::FP32};
    matrix.issue_interval = s.count("tc02_mma_issue_interval_cycles");
    matrix.result_latency = s.count("tc02_mma_result_latency_cycles");
    matrix.read_latency = s.count("tc02_mma_operand_read_cycles",0);
    a.instructions.emplace(ppu15::Bf16Mma::mnemonic, matrix);
    matrix.m = ppu15::Fp8Mma::m;
    matrix.n = ppu15::Fp8Mma::n;
    matrix.k = ppu15::Fp8Mma::k;
    matrix.input = DataType::FP8;
    if (s.contains("tc02_fp8_issue_interval_cycles")) matrix.issue_interval = s.count("tc02_fp8_issue_interval_cycles");
    if (s.contains("tc02_fp8_result_latency_cycles")) matrix.result_latency = s.count("tc02_fp8_result_latency_cycles");
    if (s.contains("tc02_fp8_operand_read_cycles")) matrix.read_latency = s.count("tc02_fp8_operand_read_cycles", 0);
    a.instructions.emplace(ppu15::Fp8Mma::mnemonic, matrix);
    a.instructions["ppu15.tsm_fragment_load"] = {OpType::LD_SRAM2REG, "LD"};
    a.instructions.at("ppu15.tsm_fragment_load").types = {DataType::BF16};
    a.instructions["ppu15.tsm_fragment_load_fp8"] = {OpType::LD_SRAM2REG, "LD"};
    a.instructions.at("ppu15.tsm_fragment_load_fp8").types = {DataType::FP8};
    a.paths[OpType::LD_SRAM2REG].access_bytes = s.count("tsm_read_bytes_per_lane");
    if (s.contains("tsm_write_bytes_per_lane")) {
        auto& path = a.paths[OpType::ST_REG2SRAM];
        path.access_bytes = s.count("tsm_write_bytes_per_lane");
        path.indexed_write_bank_model = true;
    }
    if (s.contains("copy_coalescing")) {
        auto mode = s.take("copy_coalescing");
        if (mode != "subrequest" && mode != "command")
            throw std::invalid_argument("expected copy_coalescing=subrequest or command");
        a.paths[OpType::CP_DRAM2SRAM_TMA].coalesce_copy_command = mode == "command";
    }
    cfg.gemm_register_bytes_per_block = s.count("gemm_register_bytes_per_block");
    if (s.contains("register_estimate_word_bytes"))
        cfg.register_estimate_word_bytes = s.count("register_estimate_word_bytes");
    if (s.contains("register_estimate_warp_granularity_bytes"))
        cfg.register_estimate_warp_granularity_bytes = s.count("register_estimate_warp_granularity_bytes", 0);
    if (s.contains("register_estimate_block_granularity_bytes"))
        cfg.register_estimate_block_granularity_bytes = s.count("register_estimate_block_granularity_bytes", 0);
    // Reuse the bulk transfer resource and its typed completion events for AIU loads.
    a.instructions["ppu15.aiu_load"] = {OpType::CP_DRAM2SRAM_TMA,"LD"};
    a.instructions["ppu15.cast_bf16"] = {OpType::COMPUTE,"SIMD"};
    a.instructions["ppu15.store"] = {OpType::ST_REG2DRAM,"ST"};
    a.instructions["ppu15.vector_load"] = {OpType::LD_DRAM2REG, "LD"};
    a.instructions["ppu15.spill_reload"] = {OpType::LD_DRAM2REG, "LD"};
    a.instructions["ppu15.spill_store"] = {OpType::ST_REG2DRAM, "ST"};
    a.instructions.at("ppu15.spill_reload").types = {DataType::UINT8};
    a.instructions.at("ppu15.spill_store").types = {DataType::UINT8};
    a.instructions["ppu15.shared_store"] = {OpType::ST_REG2SRAM, "ST"};
    a.instructions["ppu15.shared_load"] = {OpType::LD_SRAM2REG, "LD"};
    for (const char* op : {"add", "sub", "mul", "cast", "move", "fill"})
        a.instructions[std::string("ppu15.") + op] = {OpType::COMPUTE, "SIMD"};
    const std::set<DataType> byte_types{DataType::FP16, DataType::BF16, DataType::FP32,
        DataType::FP8, DataType::FP8_E8M0, DataType::BOOL, DataType::INT8, DataType::UINT8,
        DataType::INT16, DataType::UINT16, DataType::INT32, DataType::UINT32, DataType::INT64, DataType::UINT64};
    auto scalar_types = byte_types;
    scalar_types.insert(DataType::FP4_E2M1);
    for (const char* op : {"vector_load", "shared_store", "shared_load", "store"})
        a.instructions.at(std::string("ppu15.") + op).types = byte_types;
    for (const char* op : {"add", "sub", "mul", "cast", "move", "fill"})
        a.instructions.at(std::string("ppu15.") + op).types = scalar_types;
    for (const char* op : {"abs", "bitwise", "shift", "compare", "select", "idiv", "imod"}) {
        InstructionModel model{OpType::COMPUTE, "SIMD"};
        model.types = scalar_types;
        a.instructions.emplace(std::string("ppu15.") + op, std::move(model));
    }
    a.instructions["ppu15.clear"] = {OpType::COMPUTE, "SIMD"};
    for (const char* op : {"ppu15.commit", "ppu15.wait", "ppu15.sync"})
        a.instructions[op] = {OpType::BARRIER, ""};
    for (const char* op : {"ppu15.max", "ppu15.min", "ppu15.div"})
        a.instructions[op] = {OpType::COMPUTE, "SIMD"};
    a.instructions["ppu15.exp2"] = {OpType::COMPUTE, "SFU"};
    a.instructions["ppu15.exp"] = {OpType::COMPUTE, "SFU"};
    a.instructions["ppu15.shuffle_xor"] = {OpType::COMPUTE, "SHFL"};
    for (const char* op : {"ppu15.max", "ppu15.min", "ppu15.div", "ppu15.exp2", "ppu15.exp", "ppu15.shuffle_xor"})
        a.instructions.at(op).types = {DataType::FP32};
    if (s.contains("sfu_batch_elements")) s.count("sfu_batch_elements");
    if (s.contains("sfu_width_elements_per_cycle")) cfg.sfu_width = s.count("sfu_width_elements_per_cycle");
    if (s.contains("sfu_tail_cycles")) cfg.sfu_latency_cycles = s.count("sfu_tail_cycles",0);
    auto& div = a.instructions.at("ppu15.div");
    if (s.contains("fp32_div_width_elements_per_cycle"))
        div.service_elements_per_cycle = s.count("fp32_div_width_elements_per_cycle");
    if (s.contains("fp32_div_tail_cycles"))
        div.service_tail_cycles = s.count("fp32_div_tail_cycles",0);
    auto& shuffle = a.instructions.at("ppu15.shuffle_xor");
    shuffle.batch_elements = 32;
    if (s.contains("shuffle_issue_interval_cycles"))
        shuffle.issue_interval = s.count("shuffle_issue_interval_cycles");
    if (s.contains("shuffle_result_latency_cycles"))
        shuffle.result_latency = s.count("shuffle_result_latency_cycles");
    if (s.contains("cta_barrier_result_latency_cycles"))
        a.instructions.at("ppu15.sync").result_latency = s.count("cta_barrier_result_latency_cycles");
    a.instructions.at("ppu15.aiu_load").types = {DataType::BF16};
    a.instructions.at("ppu15.cast_bf16").types = {DataType::FP32};
    a.instructions.at("ppu15.cast_bf16").result_type = DataType::BF16;
    for (const auto& key : s.keys_with_prefix("conversion.")) {
        auto dot = key.find('.', 11);
        auto pack_start = dot == std::string::npos ? dot : key.find('.', dot + 1);
        if (pack_start == std::string::npos) throw std::invalid_argument("expected conversion.SRC.DST.PACK");
        auto source = parse_element_type(key.substr(11, dot - 11));
        auto result = parse_element_type(key.substr(dot + 1, pack_start - dot - 1));
        auto pack = integer(key.substr(pack_start + 1), 1);
        std::istringstream value(s.take(key));
        std::string component, elements, tail, extra;
        if (!(value >> component >> elements >> tail) || (value >> extra) || !a.work_rate_pipelines.count(component))
            throw std::invalid_argument(key + ": expected COMPONENT ELEMENTS_PER_CYCLE TAIL_CYCLES");
        a.conversions.emplace(std::make_tuple(source, result, pack),
                              ConversionTiming{component, integer(elements, 1), integer(tail, 0)});
    }
}

} // namespace

LaunchOptions parse_launch_options(int argc, char** argv, std::initializer_list<int> defaults) {
    LaunchOptions options{DeviceArch::H100, defaults};
    size_t dimension = 0;
    bool selected = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg.compare(0,7,"--arch=") == 0) {
            if (selected) throw std::invalid_argument("specify --arch only once");
            selected = true;
            auto name = arg.substr(7);
            if (name == "ppu15") options.arch = DeviceArch::PPU15;
            else if (name != "h100") throw std::invalid_argument("unknown --arch '" + name + "'; expected h100 or ppu15");
        } else {
            if (arg.compare(0,2,"--") == 0) throw std::invalid_argument("unknown option " + arg + "; use --arch=h100 or --arch=ppu15");
            if (dimension >= options.dimensions.size()) throw std::invalid_argument("too many workload dimensions");
            options.dimensions[dimension++] = integer(arg,1);
        }
    }
    return options;
}

SimulatorConfig load_device_profile(DeviceArch arch) {
    std::string id = arch == DeviceArch::H100 ? "h100" : "ppu15";
    auto file = profile_root() / id / "device.cfg";
    try {
        Settings s(file);
        if (s.take("arch") != id) throw std::invalid_argument("profile arch does not match " + id);
        SimulatorConfig cfg;
        auto& a = cfg.architecture;
        cfg.profile_path = file.string();
        cfg.profile_status = s.take("status");
        a.name = s.take("name");
        cfg.num_sms = s.count("cu_count");
        if (arch == DeviceArch::PPU15) {
            // Single CU event queue and memory hierarchy. Legacy warp-scheduler
            // keys are accepted when loading older PPU profiles.
            a.schedulers_per_cu = 1;
            cfg.schedule_policy = SchedulePolicy::Component;
            if (s.contains("schedulers_per_cu")) s.count("schedulers_per_cu");
            if (s.contains("scheduling_policy")) s.take("scheduling_policy");
        } else {
            a.schedulers_per_cu = s.count("schedulers_per_cu");
            const auto scheduler = s.take("scheduling_policy");
            if (scheduler == "gto") cfg.schedule_policy = SchedulePolicy::GTO;
            else if (scheduler == "rr") cfg.schedule_policy = SchedulePolicy::RR;
            else throw std::invalid_argument("unknown scheduling_policy: " + scheduler);
        }
        cfg.startup_delay_cycles = s.count("startup_delay_cycles",0);
        cfg.block_schedule_latency_cycles = s.count("block_schedule_latency_cycles",0);
        cfg.max_concurrent_blocks_per_sm = s.count("max_blocks_per_cu");
        a.capacity = {s.count("warp_slots_per_cu"),s.count("register_bytes_per_cu"),s.count("shared_bytes_per_cu")};
        cfg.core_frequency_mhz = s.rate("core_frequency_mhz");
        cfg.dram_frequency_mhz = s.rate("memory_frequency_mhz");
        cfg.dram_bandwidth_gbps = s.rate("dram_bandwidth_gbps");
        double dram_bytes_per_tick = cfg.dram_bandwidth_gbps * 1000.0 / cfg.dram_frequency_mhz;
        if (!std::isfinite(dram_bytes_per_tick) || dram_bytes_per_tick < 0.5 ||
            dram_bytes_per_tick > std::numeric_limits<int>::max())
            throw std::invalid_argument("dram_bandwidth_gbps / memory_frequency_mhz is outside the DRAM model range");
        a.device_write_miss = write_policy(s, "device_cache_write_miss");
        if (s.contains("dram_size_bytes") && s.contains("dram_size_gib"))
            throw std::invalid_argument("use exactly one of dram_size_bytes and dram_size_gib");
        cfg.dram_size_bytes = s.contains("dram_size_bytes") ? s.count<long long>("dram_size_bytes")
                                                          : s.count("dram_size_gib") * (1LL << 30);
        cfg.l2_miss_penalty_cycles = s.count("dram_latency_cycles",0);
        cfg.l2_cache_size_bytes = s.count("device_cache_bytes");
        cfg.l2_line_size_bytes = s.count("cache_line_bytes");
        cfg.l2_hit_latency_cycles = s.count("device_cache_latency_cycles",0);
        cfg.l2_bandwidth_bytes_per_cycle = s.count("device_cache_bytes_per_cycle");
        cfg.l2_write_bandwidth_bytes_per_cycle = s.count("device_cache_write_bytes_per_cycle");
        cfg.l2_queue_depth = s.count("cache_queue_depth");
        if (arch == DeviceArch::PPU15) {
            cfg.l2_max_transactions_per_cycle_per_sp = 0;
            if (s.contains("cache_transactions_per_cycle_per_scheduler"))
                s.count("cache_transactions_per_cycle_per_scheduler");
        } else {
            cfg.l2_max_transactions_per_cycle_per_sp = s.count("cache_transactions_per_cycle_per_scheduler");
        }
        cfg.sram_latency_cycles = s.count("shared_latency_cycles",0);
        cfg.sram_bandwidth_bytes_per_cycle = s.count("shared_bytes_per_cycle");
        cfg.sram_queue_depth = s.count("shared_queue_depth");
        cfg.ls_throughput_bytes = s.count("load_store_batch_bytes");
        cfg.ls_width_bytes = s.count("load_store_width_bytes");
        cfg.ls_latency_cycles = s.count("load_store_tail_cycles",0);
        if (arch == DeviceArch::H100) cfg.simd_throughput = s.count("vector_batch_elements");
        else if (s.contains("vector_batch_elements")) s.count("vector_batch_elements");
        cfg.simd_width = s.count("vector_width_elements_per_cycle");
        cfg.simd_latency_cycles = s.count("vector_tail_cycles",0);
        cfg.tma_issue_rate_bytes_per_cycle = s.count("copy_bytes_per_cycle");
        cfg.tma_setup_latency_cycles = s.count("copy_setup_cycles",0);
        cfg.tma_issue_interval_cycles = s.count("copy_command_interval_cycles");
        auto dest = s.take("copy_destination");
        if (dest == "end_to_end") a.async_load_destination = CopyDestination::EndToEnd;
        else if (dest == "shared_write_port") a.async_load_destination = CopyDestination::SharedWritePort;
        else if (dest == "dedicated_write_port") {
            a.async_load_destination = CopyDestination::DedicatedWritePort;
            a.dedicated_write_bytes_per_cycle = s.count("dedicated_write_bytes_per_cycle");
        } else throw std::invalid_argument("unknown copy_destination: " + dest);
        if (arch == DeviceArch::H100) {
            a.instructions.at("wgmma.m64n64k16").time_by_fragment_width = true;
            cfg.tensor_core_throughput = s.count("matrix_batch_elements");
            cfg.tensor_core_width = s.count("matrix_width_elements_per_cycle");
            cfg.tensor_core_latency_cycles = s.count("matrix_tail_cycles",0);
            cfg.sfu_throughput = s.count("sfu_batch_elements");
            cfg.sfu_width = s.count("sfu_width_elements_per_cycle");
            cfg.sfu_latency_cycles = s.count("sfu_tail_cycles",0);
            cfg.shfl_latency_cycles = s.count("shuffle_tail_cycles",0);
        } else configure_ppu15(cfg,s);
        s.finish();
        return cfg;
    } catch (const std::exception& e) {
        throw std::runtime_error(file.string() + ": " + e.what());
    }
}

SimulatorConfig make_h100_sxm_config() {
    return load_device_profile(DeviceArch::H100);
}

} // namespace GTSim
