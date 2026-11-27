#pragma once

#include "dag_node.h"
#include <map>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace GTSim {

// One entry per instruction encoding. The mnemonic is independent of trace names.
struct InstructionModel {
    OpType operation;
    std::string pipeline;
    int participants = 1;
    int issue_interval = 0;   // cycles per batch/instruction per FU; 0 uses pipeline defaults
    int result_latency = -1;  // cycles from issue, including issue span
    int read_latency = -1;    // cycles from final batch issue; -1 means result completion
    int batch_elements = 0;   // 0 inherits pipeline batch size
    int m = 0, n = 0, k = 0;
    DataType input = DataType::FP16, accumulator = DataType::FP32;
    // Explicit alternative to II: per-participant output fragment elements / FU width per cycle.
    bool time_by_fragment_width = false;
    std::set<DataType> types = {DataType::FP16, DataType::BF16, DataType::FP32,
                                DataType::INT8, DataType::FP8};
    std::optional<DataType> result_type = std::nullopt;
    int service_elements_per_cycle = 0; // 0 inherits the CU component rate
    int service_tail_cycles = -1;       // -1 inherits the component tail
};

struct ConversionTiming {
    std::string pipeline;
    int elements_per_cycle, tail_cycles;
};

struct AccessPath {
    int lanes = 32;
    int bank_count = 32;
    int bank_width_bytes = 4;
    int access_bytes = 4;
    int segment_bytes = 0; // 0 selects cache line size
    bool direct_to_last_level = false;
    bool coalesce_copy_command = false;
    bool indexed_write_bank_model = false;
    bool bypass_kvd = false;
};

struct LocalCacheConfig {
    int cus_per_cache = 0; // 0 selects the device-wide cache directly
    int capacity_bytes = 0;
    int read_write_bytes_per_cycle = 0;
    int write_bytes_per_cycle = 0;
    int latency_cycles = 0;
    int queue_depth = 0;
    int fabric_read_bytes_per_cycle = 0; // 0 leaves lower-cache fills unthrottled
};

// An additional named FU pipeline, private by default. Scope can be changed via fu_instances.
struct PipelineConfig {
    int elements_per_batch, elements_per_cycle, tail_latency_cycles;
};

struct Architecture {
    std::string name = "GTSim reference";
    int schedulers_per_cu = 4;
    BlockResources capacity{std::numeric_limits<int>::max(),
                            std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
    // Every scheduler in a CU can reach the configured pool. Missing entries are private.
    std::map<std::string, int> fu_instances;
    std::map<std::string, PipelineConfig> pipelines;
    std::set<std::string> work_rate_pipelines;
    std::map<std::tuple<DataType, DataType, int>, ConversionTiming> conversions;
    std::map<std::string, InstructionModel> instructions;
    std::map<OpType, AccessPath> paths;
    LocalCacheConfig local_cache;
    LocalCacheConfig kvd_cache;
    WriteMissPolicy device_write_miss = WriteMissPolicy::Allocate;
    WriteMissPolicy local_write_miss = WriteMissPolicy::Allocate;
    CopyDestination async_load_destination = CopyDestination::EndToEnd;
    int dedicated_write_bytes_per_cycle = 0;
    bool charge_global_payload_bytes = false;


    Architecture();
    void bind(DAGNode& node) const;
};

} // namespace GTSim
