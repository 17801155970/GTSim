#ifndef DAG_NODE_H
#define DAG_NODE_H
#include "shared_array.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <variant>
#include <optional>
#include <deque>
#include <map>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

namespace GTSim {

// A result published in cycle t can wake a dependent operation in t+1.
inline constexpr int dependency_wakeup_cycles = 1;

// Operation type enum for fast dispatch (avoids string operations in hot path)
enum class OpType {
    LD_SRAM2REG,    // Load from SRAM to register
    LD_SRAM2REG_DSM, // Load from remote SRAM (DSM) to register
    LD_DRAM2REG,    // Load from DRAM to register
    ST_REG2SRAM,    // Store from register to SRAM
    ST_REG2SRAM_DSM, // Store from register to remote SRAM (DSM)
    ST_REG2DRAM,    // Store from register to DRAM
    CP_DRAM2SRAM,   // Copy from DRAM to SRAM
    CP_SRAM2DRAM,   // Copy from SRAM to DRAM
    CP_DRAM2SRAM_TMA, // TMA copy from DRAM to SRAM
    CP_SRAM2DRAM_TMA, // TMA copy from SRAM to DRAM
    CP_SRAM2TMEM,     // Copy from SRAM to Tensor Memory
    MMA,            // Matrix multiply-accumulate
    WGMMA,          // Warp-group MMA (H100)
    TCGEN05_MMA,    // UMMA tcgen05 MMA (Blackwell)
    TCGEN05_ALLOC,  // Tensor Memory allocation
    TCGEN05_COMMIT, // Tensor Memory commit
    TCGEN05_WAIT,   // Tensor Memory wait
    TCGEN05_LD,     // Tensor Memory load
    TCGEN05_ST,     // Tensor Memory store
    BARRIER,        // Synchronization barrier
    COMPUTE,        // General compute operation
    OTHER           // Other operations
};

enum class IssueGroupKind {
    NONE,       // Single-warp issue
    WARPGROUP4, // 4 consecutive warps issue together
    CTA_PAIR    // 2-CTA coupled issue (for UMMA expansion)
};

// Tile information for a DAG node
struct Tile {
    static constexpr int kMaxDims = 4;

    std::int64_t r_off;  // Row offset
    std::int64_t c_off;  // Column offset
    int r;      // Row size
    int c;      // Column size

    int ndims;  // Number of dimensions (1-4); 2 keeps legacy behavior
    int dims[kMaxDims];
    std::int64_t offs[kMaxDims];

    Tile(std::int64_t r_off = 0, std::int64_t c_off = 0, int r = 0, int c = 0)
        : r_off(r_off), c_off(c_off), r(r), c(c), ndims(2) {
        dims[0] = r;
        dims[1] = c;
        dims[2] = 1;
        dims[3] = 1;
        offs[0] = r_off;
        offs[1] = c_off;
        offs[2] = 0;
        offs[3] = 0;
    }

    void set_dims(std::initializer_list<int> dims_list,
                  std::initializer_list<std::int64_t> offs_list = {}) {
        int d = 0;
        for (int v : dims_list) {
            if (d >= kMaxDims) break;
            dims[d++] = v;
        }
        if (d == 0) {
            ndims = 2;
            dims[0] = r;
            dims[1] = c;
            dims[2] = 1;
            dims[3] = 1;
        } else {
            ndims = d;
            for (int i = d; i < kMaxDims; ++i) {
                dims[i] = 1;
            }
        }

        int o = 0;
            for (auto v : offs_list) {
            if (o >= kMaxDims) break;
            offs[o++] = v;
        }
        if (o == 0) {
            offs[0] = r_off;
            offs[1] = c_off;
            offs[2] = 0;
            offs[3] = 0;
        } else {
            for (int i = o; i < kMaxDims; ++i) {
                offs[i] = 0;
            }
        }

        r = dims[0];
        c = (ndims > 1) ? dims[1] : 1;
        r_off = offs[0];
        c_off = (ndims > 1) ? offs[1] : 0;
    }

    int dim(int idx) const {
        return dims[idx];
    }

    std::int64_t off(int idx) const {
        return offs[idx];
    }

    int element_count() const {
        if (ndims <= 2) {
            return r * c;
        }
        long long total = 1;
        for (int i = 0; i < ndims; ++i) {
            total *= static_cast<long long>(dims[i]);
        }
        return static_cast<int>(total);
    }

    bool empty() const {
        if (ndims <= 2) {
            return r <= 0 || c <= 0;
        }
        for (int i = 0; i < ndims; ++i) {
            if (dims[i] <= 0) return true;
        }
        return false;
    }
};

// Memory layout for tile data
enum class WriteMissPolicy { Allocate, Forward, WriteThrough, AllocateWrittenBytes };
enum class CopyDestination { EndToEnd, SharedWritePort, DedicatedWritePort };

enum class Layout {
    RowMajor,
    ColMajor,
    Swizzled
};

// Data type for tile elements
enum class DataType {
    FP16,
    BF16,
    FP8,
    FP32,
    INT8,
    FP8_E8M0,
    FP4_E2M1,
    BOOL,
    UINT8,
    INT16,
    UINT16,
    INT32,
    UINT32,
    INT64,
    UINT64,
    FP64,
    TF32
};

inline DataType parse_element_type(std::string_view type) {
    constexpr std::pair<std::string_view, DataType> types[] = {
        {"float16", DataType::FP16}, {"bfloat16", DataType::BF16}, {"float32", DataType::FP32}, {"float64", DataType::FP64},
        {"float8_e4m3", DataType::FP8}, {"float8_e8m0fnu", DataType::FP8_E8M0},
        {"float4_e2m1fn", DataType::FP4_E2M1}, {"bool", DataType::BOOL},
        {"int8", DataType::INT8}, {"uint8", DataType::UINT8}, {"int16", DataType::INT16},
        {"uint16", DataType::UINT16}, {"int32", DataType::INT32}, {"uint32", DataType::UINT32},
        {"int64", DataType::INT64}, {"uint64", DataType::UINT64}, {"custom[tfloat32]", DataType::TF32}};
    for (const auto& [name, dtype] : types)
        if (type == name) return dtype;
    throw std::invalid_argument("unsupported element type: " + std::string(type));
}

inline std::string element_type_name(DataType type) {
    static const char* names[] = {"float16", "bfloat16", "float8_e4m3", "float32", "int8",
        "float8_e8m0fnu", "float4_e2m1fn", "bool", "uint8", "int16", "uint16", "int32",
        "uint32", "int64", "uint64", "float64", "custom[tfloat32]"};
    return names[static_cast<int>(type)];
}

inline int bytes_per_element(DataType type) {
    switch (type) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::INT16:
        case DataType::UINT16:
            return 2;
        case DataType::FP32:
        case DataType::TF32:
        case DataType::INT32:
        case DataType::UINT32:
            return 4;
        case DataType::FP64:
        case DataType::INT64:
        case DataType::UINT64:
            return 8;
        case DataType::FP8:
        case DataType::FP8_E8M0:
        case DataType::FP4_E2M1:  // Packed transfers use physical UINT8 explicitly.
        case DataType::BOOL:
        case DataType::INT8:
        case DataType::UINT8:
            return 1;
        default:
            return 2;
    }
}

struct BlockResources {
    int warps = 0;
    int register_bytes = 0;
    int shared_bytes = 0;
};

struct MatrixWork {
    int m, n, k;
    DataType input, accumulator;
    int operand_a = -1, operand_b = -1;
    bool logical_tile = false; // Otherwise this is one already-lowered instruction.
};
struct VectorWork {
    int elements;
    int reduction_axis = -1, reduction_length = 0;
    std::optional<DataType> result_type = std::nullopt;
    int conversion_pack = 0; // Elements per lane in the imported IR conversion. Zero means unspecified.
    // Each range is an independent execution command (e.g. a logical row).
    // Empty means a single range containing elements. Lowered warp commands
    // have their own explicitly configured granularity, not a logical-row pad.
    std::vector<int> execution_ranges{};
    bool lowered = false;
    // Optional command IDs for ranges that are representation pieces of the
    // same execution. Their valid elements are summed before grain alignment.
    std::vector<int> execution_groups{};
};
struct TransferWork {
    OpType path; // Encodes source, destination and engine. Tile and strides give the valid region.
    std::optional<std::uint64_t> shared_destination_byte = std::nullopt;
    std::vector<std::uint64_t> shared_destination_lanes = {};
};
using OperationWork = std::variant<std::monostate, MatrixWork, VectorWork, TransferWork>;

enum class NodeEvent { CommandAccepted, TransactionsIssued, OperandsRead, ResultReady };
struct EventEdge { NodeEvent event; int target; };

// DAG node representing a single operation
class DAGNode {
public:
    int id;                          // Unified identifier
    std::string name;                // Human-readable name
    std::string pipeline_type;       // "Tensor", "SIMD", "SFU", "LS"
    std::string op;                  // Operation (e.g., "ld.sram2reg", "mma")
    OpType op_type;                  // Parsed operation type for fast dispatch
    OperationWork work;
    std::string execution_pipeline;
    int participants = 1;
    // Unique within a block, shared by the fragments of one dynamic instruction.
    std::int64_t collective_id = -1;
    std::vector<DAGNode*> collective_members; // populated only on the leader during binding
    int segment_bytes = 0, access_bytes = 4;
    int scheduler_slot = -1;
    int first_fu_instance = -1;
    std::vector<int> batch_fu_instances; // populated for multi-batch nodes on a multi-instance pool
    int accepted_transactions = 0, expected_requests = 0;
    int issue_interval = 0, result_latency = -1, read_latency = -1, batch_elements = 0;
    int service_elements_per_cycle = 0, service_tail_cycles = -1;
    double fu_service_cycles = 0;
    int execution_elements = 0, execution_granularity = 1, matrix_quanta = 1;
    int matrix_m = 0, matrix_n = 0, matrix_k = 0;
    std::vector<int> matrix_accumulator_ready;
    std::string cost_source, work_unit;
    int flops_per_element = 0;
    int lanes = 32, banks = 32, bank_bytes = 4;
    bool direct_to_last_level = false;
    bool bypass_kvd = false;
    bool atomic_add = false;
    int atomic_elements_per_cycle = 0, atomic_tail_cycles = 0;
    bool coalesce_copy_command = false;
    bool charge_global_payload_bytes = false;
    std::uint64_t global_request_bytes = 0;
    std::array<int, 4> event_cycles{{-1, -1, -1, -1}};
    std::vector<EventEdge> event_edges;
    int warp_id;                     // Which warp (0-15) executes this
    Tile tile;                       // Tile size information
    Layout layout;                   // Tile memory layout
    DataType data_type;              // Tile element type
    int matrix_id;                   // Matrix identifier for cache indexing
    std::int64_t matrix_leading_dim;          // Leading dimension (0 means derive from tile)
    std::int64_t matrix_strides[Tile::kMaxDims]; // Per-dim strides (0 means infer)
    // For vectorized warp accesses, element offset of each lane's contiguous vector.
    std::vector<std::int64_t> lane_offsets;
    // Decoded physical TSM elements in destination lane / local slot order.
    SharedArray<int> fragment_offsets;
    // Indexed TSM read payload. access_bytes is the path's service width per lane.
    int tsm_elements_per_lane = 0;
    bool count_distinct_bank_words = false;
    // Bound once per run. Execution and the timeline use the same subrequests.
    SharedArray<int> sram_subop_bytes, sram_bank_penalties;
    std::vector<int> depends_on;     // Dependencies (node IDs)
    std::vector<DAGNode*> children;  // Downstream dependent nodes
    std::vector<int> issue_depends_on;     // Issue-order dependencies (node IDs)
    std::vector<DAGNode*> issue_children;  // Downstream nodes released on issue completion
    int register_change;             // Register allocation change in bytes

    // Execution tracking
    int start;                       // Start cycle (-1 if not started)
    int end;                         // End cycle (-1 if not finished)
    bool finished;                   // Completion flag
    int pending_transactions;        // Remaining sub-ops before completion
    int total_transactions;          // Total sub-ops for this node
    int next_transaction_index;      // Next transaction index to enqueue
    int remaining_deps;              // Remaining unresolved dependencies
    int ready_cycle;                 // Earliest cycle this node can issue
    int issue_cycle;                 // Cycle when this node is issued
    bool issue_done;                 // All sub-ops issued
    int issue_release_cycle;          // Actual wakeup point for issue-order edges
    int tma_issue_complete_cycle;    // Cycle when all TMA transactions issued

    // Bank conflicts
    int shared_bank_conflict_factor; // Additional cycles (0-31) for bank conflicts
    int setup_latency;              // Extra setup latency between sub-ops (override)
    int memory_coalesce_bytes;      // Global memory coalesce size (bytes)
    int memory_access_granularity_bytes; // Memory access granularity per thread (bytes)
    int tma_setup_latency;          // Override TMA setup latency (cycles), -1 for default
    int tma_issue_interval;         // Override TMA issue interval (cycles), -1 for default
    int tma_issue_rate_bytes_per_cycle; // Override TMA issue rate, -1 for default

    // Group-issue metadata (WGMMA/UMMA extensions)
    IssueGroupKind issue_group_kind; // Scheduling coupling kind
    int issue_group_size;            // Number of warps that co-issue (0 = infer by op type)
    int issue_group_leader_warp;     // Explicit leader warp id (-1 = infer)
    int issue_group_member_index;    // Optional member index in issue group

    // CTA/cluster coupling metadata for future 2-CTA UMMA modeling
    int cta_group_id;                // CTA group identifier (-1 = not grouped)
    int cta_group_size;              // Number of CTAs in group (1/2/...)
    int cta_group_rank;              // Rank of this CTA inside cta_group
    int peer_cta_id;                 // Paired CTA id for 2-CTA modes (-1 = none)
    int cluster_id;                  // Cluster identifier (-1 = unassigned)

    // Tensor Memory metadata (Blackwell UMMA path)
    int tmem_cols;                   // Number of TMEM columns reserved/used
    int tmem_addr;                   // Abstract TMEM address/handle

    // Thread block mapping
    int placement_hint = -1;
    bool has_placement = false;
    int sm_id;                       // SM this node is assigned to
    int thread_block_id;             // Thread block ID
    int target_sm_id;                // Target SM for remote SRAM access (-1 = local)

    DAGNode(int id, const std::string& name, const std::string& pipeline_type,
            const std::string& op, int warp_id, const std::vector<int>& depends_on,
            int register_change, const Tile& tile, DataType dtype = DataType::FP16)
        : id(id), name(name), pipeline_type(pipeline_type), op(op),
          op_type(OpType::OTHER), warp_id(warp_id), tile(tile),
          layout(Layout::RowMajor), data_type(dtype),
          matrix_id(0), matrix_leading_dim(0),
          depends_on(depends_on),
          register_change(register_change), start(-1), end(-1), finished(false),
          pending_transactions(0), total_transactions(0), next_transaction_index(0),
          remaining_deps(static_cast<int>(depends_on.size())), ready_cycle(0),
          issue_cycle(-1), issue_done(false), issue_release_cycle(-1),
          tma_issue_complete_cycle(-1),
          shared_bank_conflict_factor(0),
          setup_latency(0),
          memory_coalesce_bytes(0),
          memory_access_granularity_bytes(4),
          tma_setup_latency(-1),
          tma_issue_interval(-1),
          tma_issue_rate_bytes_per_cycle(-1),
          issue_group_kind(IssueGroupKind::NONE),
          issue_group_size(0),
          issue_group_leader_warp(-1),
          issue_group_member_index(-1),
          cta_group_id(-1),
          cta_group_size(1),
          cta_group_rank(0),
          peer_cta_id(-1),
          cluster_id(-1),
          tmem_cols(0),
          tmem_addr(-1),
          sm_id(-1), thread_block_id(-1), target_sm_id(-1) {
        for (int i = 0; i < Tile::kMaxDims; ++i) {
            matrix_strides[i] = 0;
        }
    }

    DAGNode(int id, const std::string& name, const std::string& instruction, OperationWork work,
            int warp, const Tile& tile, DataType dtype, const std::vector<int>& dependencies = {})
        : DAGNode(id, name, "", instruction, warp, dependencies, 0, tile, dtype) {
        this->work = std::move(work);
    }

    void set_matrix_strides(std::initializer_list<std::int64_t> strides) {
        int i = 0;
        for (auto v : strides) {
            if (i >= Tile::kMaxDims) break;
            matrix_strides[i++] = v;
        }
        for (; i < Tile::kMaxDims; ++i) {
            matrix_strides[i] = 0;
        }
    }

    int element_size_bytes() const {
        return bytes_per_element(data_type);
    }
};

// DAG containing all nodes for a workload
class DAG {
public:
    std::map<int, BlockResources> block_resources;
    std::vector<DAGNode*> nodes;
    std::unordered_map<int, DAGNode*> nodes_dict;
    std::unordered_map<std::string, DAGNode*> nodes_by_name;

    DAG() = default;

    void add_node(DAGNode* node) {
        nodes.push_back(node);
        nodes_dict[node->id] = node;
        nodes_by_name[node->name] = node;
    }

    DAGNode* add_node_nd(int id, const std::string& name, const std::string& pipeline_type,
                         const std::string& op, int warp_id,
                         const std::vector<int>& depends_on, int register_change,
                         std::initializer_list<int> dims,
                         std::initializer_list<std::int64_t> offs = {},
                         DataType dtype = DataType::FP16) {
        Tile tile;
        tile.set_dims(dims, offs);
        DAGNode* node = new DAGNode(id, name, pipeline_type, op, warp_id,
                                    depends_on, register_change, tile, dtype);
        add_node(node);
        return node;
    }

    void add_event_dependency(int from, NodeEvent event, int to) {
        nodes_dict.at(from)->event_edges.push_back({event, to});
    }

    void add_issue_dependency(int from_id, int to_id) {
        auto it = nodes_dict.find(to_id);
        if (it == nodes_dict.end()) throw std::invalid_argument("missing issue dependency target");
        it->second->issue_depends_on.push_back(from_id);
    }

    void build_dependency_graph(const std::string& context = "DAG") {
        for (auto* node : nodes) {
            node->children.clear();
            node->issue_children.clear();
            node->remaining_deps = static_cast<int>(node->depends_on.size() +
                                                   node->issue_depends_on.size());
            node->issue_done = false;
            node->issue_release_cycle = -1;
        }

        for (auto* node : nodes) {
            for (const auto& edge : node->event_edges) {
                if (edge.event < NodeEvent::CommandAccepted || edge.event > NodeEvent::ResultReady)
                    throw std::invalid_argument(context + ": invalid event from node " + std::to_string(node->id));
                ++nodes_dict.at(edge.target)->remaining_deps;
            }
            for (int dep_id : node->depends_on) {
                auto it = nodes_dict.find(dep_id);
                if (it != nodes_dict.end()) {
                    it->second->children.push_back(node);
                }
            }
            for (int dep_id : node->issue_depends_on) {
                auto it = nodes_dict.find(dep_id);
                if (it != nodes_dict.end()) {
                    it->second->issue_children.push_back(node);
                }
            }
        }

        std::unordered_map<int, int> degree;
        std::deque<DAGNode*> ready;
        for (auto* node : nodes) {
            degree[node->id] = node->remaining_deps;
            if (node->remaining_deps == 0) ready.push_back(node);
        }
        auto release = [&](DAGNode* child) {
            if (--degree.at(child->id) == 0) ready.push_back(child);
        };
        while (!ready.empty()) {
            auto* node = ready.front();
            ready.pop_front();
            for (auto* child : node->children) release(child);
            for (auto* child : node->issue_children) release(child);
            for (const auto& edge : node->event_edges) release(nodes_dict.at(edge.target));
        }
        for (auto* source : nodes) {
            if (!degree.at(source->id)) continue;
            auto check_edge = [&](int target, const std::string& event) {
                if (degree.at(target))
                    throw std::invalid_argument(context + ": dependency cycle blocks edge " +
                        std::to_string(source->id) + " -> " + std::to_string(target) + " (" + event + ")");
            };
            for (auto* child : source->children) check_edge(child->id, "completion");
            for (auto* child : source->issue_children) check_edge(child->id, "issue");
            for (auto edge : source->event_edges)
                check_edge(edge.target, "event " + std::to_string(static_cast<int>(edge.event)));
        }
    }

    DAGNode* get_node_by_id(int id) {
        auto it = nodes_dict.find(id);
        return (it != nodes_dict.end()) ? it->second : nullptr;
    }

    DAGNode* get_node_by_name(const std::string& name) {
        auto it = nodes_by_name.find(name);
        return (it != nodes_by_name.end()) ? it->second : nullptr;
    }

    ~DAG() {
        for (auto* node : nodes) {
            delete node;
        }
    }
};

} // namespace GTSim

#endif // DAG_NODE_H
