#ifndef MEMORY_H
#define MEMORY_H

#include "dag_node.h"
#include "shared_bandwidth.h"
#include "admission.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <array>
#include <list>
#include <map>
#include <memory>
#include <limits>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace GTSim {

inline int transfer_cycles(int bytes, std::int64_t bytes_per_cycle) {
    if (bytes_per_cycle <= 0) throw std::invalid_argument("nonpositive memory port bandwidth");
    return bytes == 0 ? 0 : 1 + (bytes - 1) / bytes_per_cycle;
}

// Memory subsystem (SRAM) with queues and bandwidth modeling
class Memory {
public:
    int requests_per_cycle = 1;
    bool shared_duplex_budget = false;
    int memory_latency;
    int memory_bandwidth;
    int memory_queue_depth;

    // Read queue (for ld.sram2reg and cp.dram2sram)
    std::vector<std::tuple<std::vector<int>, int, int>> memory_queue;  // (node_ids, bytes, complete_cycle)
    int memory_occupied_until;

    // Write queue (for st.reg2sram - separate port)
    std::vector<std::tuple<std::vector<int>, int, int>> memory_write_queue;
    int memory_write_queue_depth;
    int memory_write_bandwidth;
    int memory_write_occupied_until;

    // Bank conflict statistics
    int total_bank_conflict_cycles;
    int num_loads_with_conflicts;

    Memory(int latency, int bandwidth, int depth)
        : memory_latency(latency), memory_bandwidth(bandwidth),
          memory_queue_depth(depth), memory_occupied_until(0),
          memory_write_queue_depth(depth), memory_write_bandwidth(bandwidth),
          memory_write_occupied_until(0), total_bank_conflict_cycles(0),
          num_loads_with_conflicts(0) {}

    // Check if queue is full
    bool is_full(bool is_write = false) const {
        if (is_write) {
            return memory_write_queue.size() >= static_cast<size_t>(memory_write_queue_depth);
        } else {
            return memory_queue.size() >= static_cast<size_t>(memory_queue_depth);
        }
    }

    // Enqueue a memory request
    bool enqueue(int node_id, int bytes_val, int current_cycle,
                 int bank_conflict_factor = 0, bool is_write = false) {
        if (is_write) {
            return enqueue_write({node_id}, bytes_val, current_cycle, bank_conflict_factor);
        }
        bool accepted = enqueue_read({node_id}, bytes_val, current_cycle, bank_conflict_factor);
        if (accepted && bank_conflict_factor > 0) {
            total_bank_conflict_cycles += bank_conflict_factor;
            num_loads_with_conflicts++;
        }
        return accepted;
    }

    // Process queues and return completed node IDs
    std::vector<int> step(int current_cycle) {
        std::vector<int> completed;

        // Process read queue
        std::vector<std::tuple<std::vector<int>, int, int>> remaining_reads;
        for (const auto& [node_ids, bytes_val, complete_cycle] : memory_queue) {
            if (current_cycle >= complete_cycle) {
                completed.insert(completed.end(), node_ids.begin(), node_ids.end());
            } else {
                remaining_reads.push_back({node_ids, bytes_val, complete_cycle});
            }
        }
        memory_queue = std::move(remaining_reads);

        // Process write queue
        std::vector<std::tuple<std::vector<int>, int, int>> remaining_writes;
        for (const auto& [node_ids, bytes_val, complete_cycle] : memory_write_queue) {
            if (current_cycle >= complete_cycle) {
                completed.insert(completed.end(), node_ids.begin(), node_ids.end());
            } else {
                remaining_writes.push_back({node_ids, bytes_val, complete_cycle});
            }
        }
        memory_write_queue = std::move(remaining_writes);

        return completed;
    }

private:
    double read_service_end = 0, write_service_end = 0, shared_service_end = 0;
    double read_request_next = 0, write_request_next = 0;

    int reserve_port(int bytes, int bandwidth, int cycle, int penalty, bool write) {
        auto& service = write ? write_service_end : read_service_end;
        auto& request = write ? write_request_next : read_request_next;
        double start = std::max(double(cycle + memory_latency), service);
        if (requests_per_cycle > 0) start = std::max(start, request);
        if (shared_duplex_budget) start = std::max(start, shared_service_end);
        // FIFO reservation across both directions: finite accepted requests
        // cannot be overtaken by future traffic. Direction caps still apply.
        const int rate = shared_duplex_budget ? std::min(bandwidth, memory_bandwidth) : bandwidth;
        service = start + double(bytes) / rate + penalty;
        if (shared_duplex_budget) shared_service_end = service;
        if (requests_per_cycle > 0) request = start + 1.0 / requests_per_cycle;
        return static_cast<int>(std::ceil(service - 1e-9));
    }
    // Enqueue read request
    bool enqueue_read(const std::vector<int>& node_ids, int bytes_val,
                      int current_cycle, int bank_conflict_factor = 0) {
        if (is_full(false)) return false;

        // Calculate timing: T_sum = T_frontend + T_queuing + T_data + T_bank_conflict
        int T_frontend = memory_latency;
        int T_queuing = 0;

        if (current_cycle + T_frontend < memory_occupied_until) {
            T_queuing = memory_occupied_until - (current_cycle + T_frontend);
        }

        int T_data = transfer_cycles(bytes_val, memory_bandwidth);
        int T_bank_conflict = bank_conflict_factor;

        int T_sum = T_frontend + T_queuing + T_data + T_bank_conflict;
        int complete_cycle = requests_per_cycle == 1 && !shared_duplex_budget ? current_cycle + T_sum :
            reserve_port(bytes_val, memory_bandwidth, current_cycle, bank_conflict_factor, false);

        memory_occupied_until = complete_cycle;
        memory_queue.push_back({node_ids, bytes_val, complete_cycle});

        return true;
    }

    // Enqueue write request (no bank conflicts)
    bool enqueue_write(const std::vector<int>& node_ids, int bytes_val,
                       int current_cycle, int bank_conflict_factor = 0) {
        if (is_full(true)) return false;

        int T_frontend = memory_latency;
        int T_queuing = 0;

        if (current_cycle + T_frontend < memory_write_occupied_until) {
            T_queuing = memory_write_occupied_until - (current_cycle + T_frontend);
        }

        int T_data = static_cast<int>(std::ceil(static_cast<double>(bytes_val) / memory_write_bandwidth));
        int T_bank_conflict = bank_conflict_factor;
        int T_sum = T_frontend + T_queuing + T_data + T_bank_conflict;
        int complete_cycle = requests_per_cycle == 1 && !shared_duplex_budget ? current_cycle + T_sum :
            reserve_port(bytes_val, memory_write_bandwidth, current_cycle, bank_conflict_factor, true);

        memory_write_occupied_until = complete_cycle;
        memory_write_queue.push_back({node_ids, bytes_val, complete_cycle});

        return true;
    }
};

inline int tile_ndims(const Tile& tile) {
    return tile.ndims > 0 ? tile.ndims : 2;
}

inline bool layout_is_row_major(const DAGNode& node) {
    return node.layout == Layout::RowMajor;
}

inline int tile_total_elements(const Tile& tile) {
    if (tile.empty()) {
        return 0;
    }
    return tile.element_count();
}

inline void compute_matrix_strides(const DAGNode& node, int ndims, std::int64_t* strides) {
    for (int i = 0; i < Tile::kMaxDims; ++i) {
        strides[i] = 0;
    }

    bool have_all = true;
    for (int i = 0; i < ndims; ++i) {
        if (node.matrix_strides[i] <= 0) {
            have_all = false;
            break;
        }
    }

    if (have_all) {
        for (int i = 0; i < ndims; ++i) {
            strides[i] = node.matrix_strides[i];
        }
        return;
    }

    if (ndims == 2 && node.matrix_leading_dim > 0) {
        if (layout_is_row_major(node)) {
            strides[0] = node.matrix_leading_dim;
            strides[1] = 1;
        } else {
            strides[0] = 1;
            strides[1] = node.matrix_leading_dim;
        }
        return;
    }

    if (layout_is_row_major(node)) {
        strides[ndims - 1] = 1;
        for (int i = ndims - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * node.tile.dim(i + 1);
        }
    } else {
        strides[0] = 1;
        for (int i = 1; i < ndims; ++i) {
            strides[i] = strides[i - 1] * node.tile.dim(i - 1);
        }
    }
}

inline bool has_explicit_strides(const DAGNode& node, int ndims) {
    for (int i = 0; i < ndims; ++i) {
        if (node.matrix_strides[i] <= 0) return false;
    }
    return ndims > 0;
}

inline std::uint64_t transfer_end_byte(const DAGNode& node) {
    const auto elem = static_cast<std::uint64_t>(node.element_size_bytes());
    const auto limit = std::numeric_limits<std::uint64_t>::max() / elem;
    auto indexed_end = [&](const auto& offsets, std::uint64_t width) {
        auto [lo, hi] = std::minmax_element(offsets.begin(), offsets.end());
        if (*lo < 0 || static_cast<std::uint64_t>(*hi) > limit - width)
            throw std::invalid_argument("transfer address outside representable byte range");
        return (static_cast<std::uint64_t>(*hi) + width) * elem;
    };
    if (!node.fragment_offsets.empty()) return indexed_end(node.fragment_offsets, 1);
    if (!node.lane_offsets.empty()) {
        if (node.tile.element_count() % node.lane_offsets.size() != 0)
            throw std::invalid_argument("unequal per-lane transfer payload");
        return indexed_end(node.lane_offsets, node.tile.element_count() / node.lane_offsets.size());
    }
    std::int64_t strides[Tile::kMaxDims];
    int dims = tile_ndims(node.tile);
    compute_matrix_strides(node, dims, strides);
    std::uint64_t end = 1;
    for (int i = 0; i < dims; ++i) {
        auto offset = static_cast<std::uint64_t>(node.tile.off(i)) + node.tile.dim(i) - 1;
        if (offset > (limit - end) / strides[i])
            throw std::invalid_argument("transfer address outside representable byte range");
        end += offset * strides[i];
    }
    return end * elem;
}

inline void compute_dim_order(const DAGNode& node, const std::int64_t* strides, int ndims, int* order) {
    for (int i = 0; i < ndims; ++i) {
        order[i] = i;
    }
    if (has_explicit_strides(node, ndims)) {
        // Smallest stride is the fastest-changing dimension.
        std::stable_sort(order, order + ndims, [&](int a, int b) {
            auto sa = strides[a];
            auto sb = strides[b];
            if (sa <= 0 && sb <= 0) return a < b;
            if (sa <= 0) return false;
            if (sb <= 0) return true;
            if (sa != sb) return sa < sb;
            return a < b;
        });
    } else {
        // Fall back to layout-based order.
        if (layout_is_row_major(node)) {
            std::reverse(order, order + ndims);
        }
    }
}

inline void compute_sram_address_params(const DAGNode& node, int& elem_bytes,
                                        std::int64_t* strides, int& ndims) {
    elem_bytes = node.element_size_bytes();
    ndims = tile_ndims(node.tile);
    compute_matrix_strides(node, ndims, strides);
}

inline std::uint64_t compute_sram_element_addr(const DAGNode& node, int linear_index,
                                               int elem_bytes, const std::int64_t* strides,
                                               int ndims) {
    if (!node.lane_offsets.empty()) {
        int width = node.tile.element_count() / static_cast<int>(node.lane_offsets.size());
        return (static_cast<std::uint64_t>(node.lane_offsets[linear_index / width]) +
                linear_index % width) * elem_bytes;
    }
    std::uint64_t elem_index = 0;
    int remaining = linear_index;
    int order[Tile::kMaxDims];
    compute_dim_order(node, strides, ndims, order);
    for (int oi = 0; oi < ndims; ++oi) {
        int i = order[oi];
        int dim = node.tile.dim(i);
        int idx = (dim > 0) ? (remaining % dim) : 0;
        remaining = (dim > 0) ? (remaining / dim) : 0;
        elem_index += (static_cast<std::uint64_t>(node.tile.off(i)) + idx) *
                      static_cast<std::uint64_t>(strides[i]);
    }
    return elem_index * static_cast<std::uint64_t>(elem_bytes);
}

inline int get_access_granularity_bytes(const DAGNode& node) {
    if (node.access_bytes > 0) {
        return node.access_bytes;
    }
    return 4;
}

// Visit each physical span of a single service beat, including partial elements.
template <typename Visitor>
inline void visit_tsm_read_beat(const DAGNode& node, int first_byte, int bytes_per_lane, Visitor visit) {
    int width = node.tsm_elements_per_lane;
    int active = node.tile.element_count() / width;
    int elem = node.element_size_bytes();
    for (int lane = 0; lane < active; ++lane) {
        for (int byte = first_byte; byte < first_byte + bytes_per_lane;) {
            int slot = byte / elem;
            auto start = node.fragment_offsets.empty() ? static_cast<std::uint64_t>(node.lane_offsets[lane]) + slot
                                                      : static_cast<std::uint64_t>(node.fragment_offsets[lane * width + slot]);
            int size = std::min(elem - byte % elem, first_byte + bytes_per_lane - byte);
            visit(static_cast<std::uint64_t>(start) * elem + byte % elem, size);
            byte += size;
        }
    }
}

inline int compute_sram_subops(const DAGNode& node, int access_granularity_bytes,
                               std::vector<int>* subop_bytes = nullptr,
                               std::vector<int>* subop_conflicts = nullptr,
                               std::optional<int> read_bandwidth = std::nullopt) {
    const int kBankWidthBytes = node.bank_bytes;
    const int kBankCount = node.banks;

    if (subop_bytes) {
        subop_bytes->clear();
    }
    if (subop_conflicts) {
        subop_conflicts->clear();
    }

    if (node.tile.empty()) {
        if (subop_bytes) {
            subop_bytes->push_back(0);
        }
        if (subop_conflicts) {
            subop_conflicts->push_back(0);
        }
        return 1;
    }

    int elem_bytes = 0;
    int ndims = 0;
    std::int64_t strides[Tile::kMaxDims];
    compute_sram_address_params(node, elem_bytes, strides, ndims);
    int total_elements = tile_total_elements(node.tile);

    int access_bytes = access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread = 1 + (access_bytes - 1) / elem_bytes;
    int payload = node.tsm_elements_per_lane * elem_bytes;
    // Indexed reads advance in bytes per active lane. Legacy tiles advance in elements.
    int active = payload ? total_elements / node.tsm_elements_per_lane : node.lanes;
    int unit_bytes = payload ? 1 : elem_bytes;
    int total_units = payload ? total_elements * elem_bytes : total_elements;
    int lane_units = payload ? std::min(access_bytes, payload) : elems_per_thread;
    int units_per_subop = static_cast<int>(std::min<std::int64_t>(total_units, std::int64_t(active) * lane_units));
    int subops = 1 + (total_units - 1) / units_per_subop;

    if (!subop_bytes && !subop_conflicts) {
        return std::max(1, subops);
    }

    for (int subop = 0; subop < subops; ++subop) {
        int base_idx = subop * units_per_subop;
        int count = std::min(total_units - base_idx, units_per_subop);
        if (subop_bytes) {
            subop_bytes->push_back(count * unit_bytes);
        }
        if (subop_conflicts) {
            int conflicts = 0;
            std::vector<bool> bank_used(kBankCount, false);
            std::unordered_map<std::uint64_t, int> word_counts;

            if (node.count_distinct_bank_words) {
                // One read port per bank, parallel banks, broadcast within a word.
                std::vector<int> depth(kBankCount);
                std::unordered_set<std::uint64_t> words;
                int bank_cycles = 0;
                auto count_span = [&](std::uint64_t addr, int size) {
                    for (auto word = addr / kBankWidthBytes; word <= (addr + size - 1) / kBankWidthBytes; ++word)
                        if (words.insert(word).second)
                            bank_cycles = std::max(bank_cycles, ++depth[word % kBankCount]);
                };
                if (payload) {
                    visit_tsm_read_beat(node, base_idx / active, count / active, count_span);
                } else {
                    for (int i = 0; i < count; ++i)
                        count_span(compute_sram_element_addr(node, base_idx + i, elem_bytes, strides, ndims), elem_bytes);
                }
                // Bank ports and aggregate bandwidth serve the same bytes concurrently.
                // Standalone geometry queries assume one word per bank per cycle.
                auto bandwidth = read_bandwidth ? std::int64_t(*read_bandwidth) : std::int64_t(kBankCount) * kBankWidthBytes;
                conflicts = std::max(0, bank_cycles - transfer_cycles(count * unit_bytes, bandwidth));
            } else if (node.layout == Layout::Swizzled) {
                conflicts = 0;
            } else {
                for (int t = 0; t < node.lanes; ++t) {
                    for (int e = 0; e < elems_per_thread; ++e) {
                        int linear = base_idx + t * elems_per_thread + e;
                        if (linear >= total_elements) {
                            break;
                        }
                        std::uint64_t addr =
                            compute_sram_element_addr(node, linear, elem_bytes, strides, ndims);
                        if (elem_bytes < kBankWidthBytes) {
                            std::uint64_t word_addr = addr / kBankWidthBytes;
                            int capacity = kBankWidthBytes / elem_bytes;
                            if (word_counts[word_addr] >= capacity) {
                                conflicts++;
                            }
                            word_counts[word_addr] += 1;
                        } else {
                            int words = (elem_bytes + kBankWidthBytes - 1) / kBankWidthBytes;
                            for (int w = 0; w < words; ++w) {
                                int bank = static_cast<int>(((addr + static_cast<std::uint64_t>(w) *
                                                             kBankWidthBytes) /
                                                             kBankWidthBytes) % kBankCount);
                                if (bank_used[bank]) {
                                    conflicts++;
                                } else {
                                    bank_used[bank] = true;
                                }
                            }
                        }
                    }
                }
            }
            subop_conflicts->push_back(conflicts);
        }
    }

    return std::max(1, subops);
}

inline int compute_sram_subop_bytes(const DAGNode& node, int access_granularity_bytes,
                                    int subop_index) {
    if (subop_index < 0) {
        return 0;
    }
    std::vector<int> subop_bytes;
    compute_sram_subops(node, access_granularity_bytes, &subop_bytes);
    if (subop_index >= static_cast<int>(subop_bytes.size())) {
        return 0;
    }
    return subop_bytes[static_cast<size_t>(subop_index)];
}

inline int compute_sram_subop_conflict(const DAGNode& node, int access_granularity_bytes,
                                       int subop_index, std::optional<int> read_bandwidth = std::nullopt) {
    if (subop_index < 0) {
        return 0;
    }
    if (!node.count_distinct_bank_words && node.layout == Layout::Swizzled) {
        return 0;
    }
    std::vector<int> subop_conflicts;
    compute_sram_subops(node, access_granularity_bytes, nullptr, &subop_conflicts, read_bandwidth);
    if (subop_index >= static_cast<int>(subop_conflicts.size())) {
        return 0;
    }
    return subop_conflicts[static_cast<size_t>(subop_index)];
}

struct CacheLineKey {
    int matrix_id;
    std::uint64_t line_addr;

    bool operator==(const CacheLineKey& other) const {
        return matrix_id == other.matrix_id && line_addr == other.line_addr;
    }
};

struct CacheLineKeyHash {
    std::size_t operator()(const CacheLineKey& key) const {
        std::size_t h1 = std::hash<int>{}(key.matrix_id);
        std::size_t h2 = std::hash<std::uint64_t>{}(key.line_addr);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

inline int compute_dram_subops(const DAGNode& node, int access_granularity_bytes) {
    if (node.tile.empty()) {
        return 1;
    }
    int elem_bytes = node.element_size_bytes();
    int access_bytes = access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread = std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = node.lanes * elems_per_thread;
    int total_elements = tile_total_elements(node.tile);
    int subops = (total_elements + elems_per_subop - 1) / elems_per_subop;
    return std::max(1, subops);
}

struct CacheByteRange {
    int begin;
    int end;
};

using CacheByteRanges = std::vector<CacheByteRange>;

inline void merge_cache_ranges(CacheByteRanges& ranges) {
    std::sort(ranges.begin(), ranges.end(), [](auto a, auto b) { return a.begin < b.begin; });
    std::size_t count = 0;
    for (const auto range : ranges) {
        if (count && range.begin <= ranges[count-1].end)
            ranges[count-1].end = std::max(ranges[count-1].end, range.end);
        else
            ranges[count++] = range;
    }
    ranges.resize(count);
}

inline CacheByteRanges subtract_cache_ranges(const CacheByteRanges& requested, const CacheByteRanges& covered) {
    CacheByteRanges missing;
    std::size_t i = 0;
    for (auto span : requested) {
        while (i < covered.size() && covered[i].end <= span.begin) ++i;
        while (i < covered.size() && covered[i].begin < span.end) {
            if (span.begin < covered[i].begin) missing.push_back({span.begin, covered[i].begin});
            span.begin = std::max(span.begin, covered[i].end);
            if (span.begin >= span.end) break;
            ++i;
        }
        if (span.begin < span.end) missing.push_back(span);
    }
    return missing;
}

inline int cache_range_bytes(const CacheByteRanges& ranges) {
    int bytes = 0;
    for (auto range : ranges) bytes += range.end - range.begin;
    return bytes;
}

struct GlobalMemoryRequest {
    CacheLineKey key;
    int bytes;
    CacheByteRanges ranges{}; // Empty represents bytes contiguous from key.line_addr.
};

inline std::vector<GlobalMemoryRequest> compute_dram_requests(const DAGNode& node,
                                                              int access_granularity_bytes,
                                                              std::optional<int> subop,
                                                              int segment_bytes) {
    std::vector<GlobalMemoryRequest> requests;
    if (node.tile.empty() || (subop && *subop < 0)) return requests;
    int elem_bytes = 0;
    int ndims = 0;
    std::int64_t strides[Tile::kMaxDims];
    compute_sram_address_params(node, elem_bytes, strides, ndims);
    int access_bytes = access_granularity_bytes > 0 ? access_granularity_bytes : 4;
    int elems_per_thread = std::max(1, (access_bytes + elem_bytes - 1) / elem_bytes);
    int elems_per_subop = node.lanes * elems_per_thread;
    int total_elements = tile_total_elements(node.tile);
    const std::int64_t first = subop ? std::int64_t(*subop) * elems_per_subop : 0;
    const auto end = subop ? std::min<std::int64_t>(total_elements, first + elems_per_subop) : total_elements;

    std::unordered_map<std::uint64_t, std::size_t> segments;
    std::unordered_set<std::uint64_t> seen_elements;
    auto add = [&](std::uint64_t address, int bytes) -> GlobalMemoryRequest& {
        auto [entry, inserted] = segments.try_emplace(address, requests.size());
        if (inserted) requests.push_back({{node.matrix_id, address}, bytes});
        return requests[entry->second];
    };
    for (auto i = first; i < end; ++i) {
        auto address = compute_sram_element_addr(node, static_cast<int>(i), elem_bytes, strides, ndims);
        if (!node.charge_global_payload_bytes) {
            add(address - address % segment_bytes, segment_bytes);
            continue;
        }
        // Distinct elements in this request cover disjoint bytes. Repeated
        // lane addresses may share a transaction within the coalescing scope.
        if (!seen_elements.insert(address).second) continue;
        for (int remaining = elem_bytes; remaining > 0;) {
            int offset = address % segment_bytes;
            int bytes = std::min(remaining, segment_bytes - offset);
            auto& request = add(address - offset, 0);
            request.bytes += bytes;
            auto& ranges = request.ranges;
            if (!ranges.empty() && ranges.back().end == offset)
                ranges.back().end += bytes;
            else
                ranges.push_back({offset, offset + bytes});
            address += bytes;
            remaining -= bytes;
        }
    }
    for (auto& request : requests) {
        merge_cache_ranges(request.ranges);
        if (request.ranges.size() == 1 && request.ranges.front().begin == 0)
            request.ranges.clear();
    }
    return requests;
}

inline std::vector<CacheLineKey> compute_dram_subop_lines(const DAGNode& node,
                                                          int access_granularity_bytes,
                                                          int subop_index,
                                                          int line_size_bytes) {
    std::vector<CacheLineKey> lines;
    for (const auto& request : compute_dram_requests(node, access_granularity_bytes, subop_index, line_size_bytes))
        lines.push_back(request.key);
    return lines;
}

inline int compute_dram_total_transactions(const DAGNode& node,
                                           int access_granularity_bytes,
                                           int line_size_bytes,
                                           int coalesce_factor) {
    int subops = compute_dram_subops(node, access_granularity_bytes);
    int total = 0;
    for (int subop = 0; subop < subops; ++subop) {
        int lines = static_cast<int>(
            compute_dram_subop_lines(node, access_granularity_bytes, subop, line_size_bytes).size());
        total += lines * std::max(1, coalesce_factor);
    }
    return std::max(1, total);
}

// A returned read supplies bytes to a pending miss. Forwarded writes can
// acknowledge their original transaction. Dirty evictions need no node ack.
struct WritebackBatch {
    int pending_bytes = 0;
};

struct LowerTransfer {
    CacheLineKey key;
    int bytes;
    bool write;
    std::optional<int> acknowledge;
    bool write_allocate_fill = false;
    CacheByteRanges ranges{};
    bool writeback = false;
    // Owned by the originating cache. Each hop retains the original transfer
    // in its completion token, including this batch identity.
    std::shared_ptr<WritebackBatch> writeback_batch{};
    int endpoint = -1;
};

class DRAMModel {
public:
    struct Request {
        LowerTransfer transfer;
        int ready_cycle;
    };

    DRAMModel(int bandwidth_bytes_per_cycle, int latency_cycles, int line_size_bytes,
              double core_freq_mhz, double dram_freq_mhz)
        : bandwidth_bytes_per_cycle(bandwidth_bytes_per_cycle),
          latency_cycles(latency_cycles),
          line_size_bytes(line_size_bytes),
          freq_ratio(dram_freq_mhz / core_freq_mhz),
          budget_bytes(0.0) {}

    void enqueue(LowerTransfer transfer, int current_cycle) {
        requests.push_back({transfer, current_cycle + latency_cycles});
    }

    std::vector<LowerTransfer> step(int current_cycle) {
        std::vector<LowerTransfer> completed;
        budget_bytes += static_cast<double>(bandwidth_bytes_per_cycle) * freq_ratio;
        // Requests enter in order with the same fixed latency. Carry only partial
        // service of a ready head request; idle/latency cycles buy no future bandwidth.
        while (!requests.empty() && requests.front().ready_cycle <= current_cycle) {
            const auto& transfer = requests.front().transfer;
            if (budget_bytes < transfer.bytes) return completed;
            budget_bytes -= transfer.bytes;
            completed.push_back(transfer);
            requests.pop_front();
        }
        budget_bytes = 0.0;
        return completed;
    }
    bool busy() const { return !requests.empty(); }

private:
    int bandwidth_bytes_per_cycle;
    int latency_cycles;
    int line_size_bytes;
    double freq_ratio;
    double budget_bytes;
    std::deque<Request> requests;
};

class L2Cache {
public:
    struct Transaction {
        int node_id;
        CacheLineKey key;
        bool is_write;
        int bytes;
        bool write_allocate_fill;
        CacheByteRanges ranges;
        bool writeback;
        int endpoint = -1;
    };


    struct CacheLineState {
        bool dirty;
        std::list<CacheLineKey>::iterator lru_it;
        CacheByteRanges partial; // Empty denotes a fully valid line.
        CacheByteRanges dirty_ranges; // Effective-byte mode tracks dirty bytes separately.
    };

    struct FillWaiter {
        int node_id;
        CacheByteRanges remaining;
    };

    struct MSHREntry {
        std::vector<FillWaiter> waiting;
        CacheByteRanges in_flight;
        bool any_write = false;
    };

    L2Cache(int cache_size_bytes, int line_size_bytes, int hit_latency_cycles,
            int l2_bandwidth_bytes_per_cycle,
            int l2_write_bandwidth_bytes_per_cycle, int l2_queue_depth,
            bool bypass_cache,
            int dram_bandwidth_bytes_per_cycle, int dram_latency_cycles,
            double core_freq_mhz, double dram_freq_mhz, int fabric_read_bytes_per_cycle = 0,
            bool effective_byte_fills = false)
        : line_size_bytes(line_size_bytes),
          hit_latency_cycles(hit_latency_cycles),
          l2_bandwidth_bytes_per_cycle(l2_bandwidth_bytes_per_cycle),
          l2_write_bandwidth_bytes_per_cycle(l2_write_bandwidth_bytes_per_cycle),
          l2_queue_depth(l2_queue_depth),
          bypass_cache(bypass_cache),
          max_lines(static_cast<size_t>(cache_size_bytes / line_size_bytes)),
          fabric_read_bytes_per_cycle(fabric_read_bytes_per_cycle),
          effective_byte_fills(effective_byte_fills),
          dram(dram_bandwidth_bytes_per_cycle, dram_latency_cycles, line_size_bytes,
               core_freq_mhz, dram_freq_mhz) {}


    Admission transaction_admission() {
        bool inflight_full = effective_byte_fills && outstanding_requests >= inflight_limit;
        bool ingress_full = l2_queue_read.size() + l2_queue_write.size() >= static_cast<size_t>(l2_queue_depth);
        if (inflight_full && last_inflight_block != flow_cycle) {
            last_inflight_block = flow_cycle;
            ++inflight_full_cycles;
        }
        if (ingress_full && last_ingress_block != flow_cycle) {
            last_ingress_block = flow_cycle;
            ++ingress_full_cycles;
        }
        if (inflight_full) return Admission::InflightFull;
        return ingress_full ? Admission::IngressFull : Admission::Accepted;
    }

    bool can_accept_transaction() {
        return transaction_admission() == Admission::Accepted;
    }

    int get_line_size_bytes() const {
        return line_size_bytes;
    }

    int get_transaction_count(const DAGNode& node) const {
        return get_total_transaction_count(node);
    }

    bool enqueue_source_request(DAGNode& node, bool is_write, const GlobalMemoryRequest& request) {
        return enqueue_source_request_result(node, is_write, request) == Admission::Accepted;
    }

    Admission enqueue_source_request_result(DAGNode& node, bool is_write, const GlobalMemoryRequest& request) {
        if (node.atomic_add) return enqueue_atomic(node, request);
        auto admission = transaction_admission();
        if (admission != Admission::Accepted) return admission;
        if (!enqueue_transaction_key(node.id, request.key, is_write, request.bytes, false,
                                     request.ranges, false, fabric ? node.sm_id / source_cus_per_endpoint : endpoint))
            throw std::logic_error("cache admission changed without intervening service");
        node.global_request_bytes += request.bytes;
        return Admission::Accepted;
    }

    int transaction_segment_bytes(const DAGNode& node) const {
        return node.segment_bytes > 0 ? node.segment_bytes : line_size_bytes;
    }

    L2Cache* downstream = nullptr;
    int endpoint = -1;
    int source_cus_per_endpoint = 1;
    std::unique_ptr<SharedBandwidth> fabric;
    SharedBandwidth::Gate fabric_receive_gate, fabric_write_gate;
    SharedBandwidth::Gate receive_gate() {
        if (!fabric_receive_gate) fabric_receive_gate = std::make_shared<const SharedBandwidth::Ready>(
            [this](int) { return can_receive_data(); });
        return fabric_receive_gate;
    }
    void configure_fabric(int endpoints, int read_cap, int write_cap, int latency) {
        fabric = std::make_unique<SharedBandwidth>(endpoints, l2_bandwidth_bytes_per_cycle,
            read_cap, write_cap, l2_write_bandwidth_bytes_per_cycle, latency);
        fabric_write_gate = std::make_shared<const SharedBandwidth::Ready>(
            [this](int) { return can_receive_data() && fabric_ready_writes.empty(); });
    }
    bool busy() const {
        return outstanding_requests || writeback_bytes || !unsent.empty() || !deferred_fills.empty() ||
            !pending_read_fills.empty() || draining_victim || dram.busy() || (fabric && fabric->busy());
    }
    bool can_receive_data() const {
        return deferred_fills.empty() && !draining_victim && writeback_bytes < writeback_limit_bytes;
    }
    bool is_kvd = false;
    L2Cache* entry_for(const DAGNode& node) {
        auto* cache = this;
        if (node.direct_to_last_level) {
            while (cache->downstream) cache = cache->downstream;
        } else if (node.bypass_kvd && is_kvd) {
            cache = downstream;
        }
        return cache;
    }
    WriteMissPolicy write_miss = WriteMissPolicy::Allocate;
    int inflight_limit = 1024;
    int writeback_limit_bytes = 262144;
    int outstanding_requests = 0, peak_requests = 0;
    int writeback_bytes = 0, peak_writeback_bytes = 0;
    std::uint64_t inflight_full_cycles = 0, ingress_full_cycles = 0, writeback_blocked_cycles = 0;
    std::uint64_t downstream_read_bytes = 0, downstream_write_bytes = 0;
    std::uint64_t downstream_write_allocate_read_bytes = 0;
    std::uint64_t downstream_writeback_bytes = 0;
    std::uint64_t completed_downstream_write_bytes = 0, completed_downstream_writeback_bytes = 0;
    int last_downstream_write_cycle = -1, last_downstream_writeback_cycle = -1;
    std::uint64_t request_bytes = 0, hit_bytes = 0, downstream_bytes = 0;
    std::uint64_t read_lookups = 0, read_hits = 0, read_merged_misses = 0;
    std::uint64_t read_lookup_bytes = 0, read_hit_bytes = 0;
    bool enqueue_transaction_key(int node_id, CacheLineKey key, bool is_write, int bytes = 0,
                                 bool write_allocate_fill = false, CacheByteRanges ranges = {},
                                 bool writeback = false, int source_endpoint = -1) {
        if (!can_accept_transaction()) return false;
        ++outstanding_requests;
        peak_requests = std::max(peak_requests, outstanding_requests);
        int offset = key.line_addr % line_size_bytes;
        key.line_addr -= offset;
        int size = bytes > 0 ? bytes : line_size_bytes;
        if (offset && bytes > 0) {
            if (ranges.empty()) ranges.push_back({0, size});
            for (auto& range : ranges) {
                range.begin += offset;
                range.end += offset;
            }
        }
        Transaction tx{node_id, key, is_write, size, write_allocate_fill, std::move(ranges), writeback, source_endpoint};
        if (fabric) {
            if (source_endpoint < 0 || source_endpoint >= int(fabric->stats.size()))
                throw std::invalid_argument("LLC/Fabric request lacks a valid CE endpoint");
            int token = next_fill_token--;
            fabric_transactions.emplace(token, tx);
            tx.node_id = token;
        }
        (is_write ? l2_queue_write : l2_queue_read).push_back(std::move(tx));
        request_bytes += size;
        return true;
    }

    int get_subop_count(const DAGNode& node) const {
        int access_bytes = get_access_granularity_bytes(node);
        return compute_dram_subops(node, access_bytes);
    }

    int get_total_transaction_count(const DAGNode& node) const {
        int total = 0;
        for (int i = 0; i < get_subop_count(node); ++i)
            total += static_cast<int>(get_dram_requests(node, i).size());
        return std::max(1, total);
    }

    std::vector<GlobalMemoryRequest> get_dram_requests(const DAGNode& node, std::optional<int> subop) const {
        return compute_dram_requests(node, get_access_granularity_bytes(node), subop,
                                     transaction_segment_bytes(node));
    }

    std::vector<int> step(int current_cycle) {
        std::vector<int> completed;
        writeback_blocked = false;
        flow_cycle = current_cycle;
        progress_eviction(current_cycle);
        while (!deferred_fills.empty()) {
            auto transfer = deferred_fills.front();
            if (!ensure_space(transfer.key, current_cycle)) break;
            deferred_fills.pop_front();
            finish_transfer(transfer, current_cycle);
        }
        service_read_fills(current_cycle);

        // Drain completion queue
        std::vector<std::pair<int, int>> remaining_completions;
        for (const auto& [node_id, complete_cycle] : completion_queue) {
            if (current_cycle >= complete_cycle) {
                if (fabric) {
                    auto tx = fabric_transactions.at(node_id);
                    if (tx.is_write) retire_fabric_transaction(node_id);
                    else {
                        auto target = fills.find(tx.node_id);
                        auto gate = target == fills.end() ? SharedBandwidth::Gate{} : target->second.cache->receive_gate();
                        fabric->enqueue_gated(tx.endpoint, false, tx.bytes, std::move(gate),
                            [this,node_id](int) { retire_fabric_transaction(node_id); });
                    }
                } else {
                    completed.push_back(node_id);
                    --outstanding_requests;
                }
            } else {
                remaining_completions.push_back({node_id, complete_cycle});
            }
        }
        completion_queue = std::move(remaining_completions);

        if (fabric) {
            // Lookup/miss handling is not a second LLC/Fabric byte charge.
            while (!l2_queue_read.empty()) {
                auto tx = std::move(l2_queue_read.front()); l2_queue_read.pop_front();
                service(tx, current_cycle, !bypass_cache && max_lines > 0);
            }
            while (!l2_queue_write.empty()) {
                auto tx = std::move(l2_queue_write.front()); l2_queue_write.pop_front();
                fabric->enqueue_gated(tx.endpoint, true, tx.bytes, fabric_write_gate,
                    [this,tx](int cycle) {
                        if (can_service_write(tx,cycle)) service(tx,cycle,!bypass_cache && max_lines > 0);
                        else fabric_ready_writes.push_back(tx);
                    });
            }
            while (!fabric_ready_writes.empty()) {
                const auto& tx = fabric_ready_writes.front();
                if (!can_service_write(tx,current_cycle)) break;
                service(tx,current_cycle,!bypass_cache && max_lines > 0);
                fabric_ready_writes.pop_front();
            }
            fabric->step(current_cycle);
            completed.insert(completed.end(), fabric_retired.begin(), fabric_retired.end());
            fabric_retired.clear();
        } else {
        // Carry only the remainder of a partially funded next transaction.
        // Reads may use unused aggregate bandwidth. An empty queue banks no credit.
        std::int64_t total_budget = l2_bandwidth_bytes_per_cycle + total_credit;
        std::int64_t write_port_budget = l2_write_bandwidth_bytes_per_cycle + write_credit;
        auto write_budget = std::min(total_budget, write_port_budget);
        const bool cache_enabled = (!bypass_cache && max_lines > 0);
        std::int64_t writes_processed = 0;
        bool write_stalled = false;
        while (!l2_queue_write.empty() && writes_processed + l2_queue_write.front().bytes <= write_budget) {
            if (!can_service_write(l2_queue_write.front(), current_cycle)) {
                write_stalled = true;
                break;
            }
            auto tx = std::move(l2_queue_write.front());
            l2_queue_write.pop_front();
            writes_processed += tx.bytes;

            service(tx, current_cycle, cache_enabled);
        }

        auto read_budget = total_budget - writes_processed;
        const bool write_waits_for_shared_budget = !l2_queue_write.empty() &&
            l2_queue_write.front().bytes <= write_port_budget - writes_processed;
        // A write that has earned its port credit claims the aggregate remainder.
        // Otherwise short reads could spend it every cycle and starve a full-line write.
        if (write_waits_for_shared_budget) read_budget = 0;
        std::int64_t reads_processed = 0;
        while (!l2_queue_read.empty() && reads_processed + l2_queue_read.front().bytes <= read_budget) {
            auto tx = std::move(l2_queue_read.front());
            l2_queue_read.pop_front();
            reads_processed += tx.bytes;

            service(tx, current_cycle, cache_enabled);
        }

        auto carry = [](const auto& queue, std::int64_t unused) {
            return queue.empty() ? std::int64_t{0} : std::min(unused, std::int64_t(queue.front().bytes - 1));
        };
        auto total_unused = total_budget - writes_processed - reads_processed;
        if (write_waits_for_shared_budget)
            total_credit = carry(l2_queue_write, total_unused);
        else if (!l2_queue_read.empty())
            total_credit = carry(l2_queue_read, total_unused);
        else if (l2_queue_write.empty() || write_port_budget < total_budget)
            total_credit = 0;
        else
            total_credit = carry(l2_queue_write, total_unused);
        auto write_unused = write_port_budget - writes_processed;
        if (write_waits_for_shared_budget) {
            // Keep the funded write plus one cycle's fractional remainder while
            // waiting for the shared port. Dropping a byte here reduces sustained I/O.
            auto limit = std::int64_t(l2_queue_write.front().bytes) + l2_write_bandwidth_bytes_per_cycle - 1;
            write_credit = std::min(write_unused, limit);
        } else {
            write_credit = carry(l2_queue_write, write_unused);
        }
        if (write_stalled) {
            int bytes = l2_queue_write.front().bytes;
            total_credit = std::min(total_credit, std::int64_t(std::max(0, bytes - l2_bandwidth_bytes_per_cycle)));
            write_credit = std::min(write_credit, std::int64_t(std::max(0, bytes - l2_write_bandwidth_bytes_per_cycle)));
        }
        }
        if (downstream) {
            while (!unsent.empty() && downstream->can_accept_transaction()) {
                auto request = unsent.front();
                unsent.pop_front();
                int token = downstream->next_fill_token--;
                downstream->fills.emplace(token, Fill{this, request});
                downstream->enqueue_transaction_key(token, request.key, request.write, request.bytes,
                                                    request.write_allocate_fill, request.ranges, request.writeback,
                                                    request.endpoint < 0 ? endpoint : request.endpoint);
            }
        } else {
            for (const auto& transfer : dram.step(current_cycle)) finish_transfer(transfer, current_cycle);
        }
        if (writeback_blocked) ++writeback_blocked_cycles;
        progress_atomics(completed, current_cycle);
        return completed;
    }

    void deliver_fills(std::vector<int>& completed, int cycle) {
        completed.erase(std::remove_if(completed.begin(), completed.end(), [&](int token) {
            if (token >= 0) return false;
            auto fill = fills.at(token);
            fills.erase(token);
            if (!fabric && !fill.transfer.write && fill.cache->fabric_read_bytes_per_cycle > 0)
                fill.cache->pending_read_fills.push_back(fill.transfer);
            else
                fill.cache->finish_transfer(fill.transfer, cycle);
            return true;
        }), completed.end());
    }

private:
    // Atomic requests hold only overlapping byte ranges from the read admission
    // through the write acknowledgement. Other addresses may progress in parallel.
    // Both phases use the normal LLC/fabric/DRAM queues and effective byte ranges.
    using AtomicSpan = std::pair<std::int64_t, std::int64_t>;
    struct AtomicRequest {
        DAGNode* node;
        GlobalMemoryRequest request;
        int phase = 0, ready = 0;
        std::vector<AtomicSpan> locked;
    };
    std::map<int, AtomicRequest> atomics;
    // Accepted atomic ranges are mutually disjoint. Each overlap query needs
    // only the predecessor and successor in the corresponding matrix index.
    std::map<int, std::map<std::int64_t, std::int64_t>> atomic_ranges;
    std::multimap<int, int> atomic_write_deadlines;
    std::set<int> atomic_ready_writes;
    double atomic_service_ready = 0;

    static std::vector<AtomicSpan> atomic_spans(const GlobalMemoryRequest& request) {
        std::vector<AtomicSpan> spans;
        if (request.ranges.empty()) {
            if (request.bytes > 0)
                spans.emplace_back(request.key.line_addr, request.key.line_addr + request.bytes);
        } else {
            for (auto range : request.ranges)
                if (range.begin < range.end)
                    spans.emplace_back(request.key.line_addr + range.begin, request.key.line_addr + range.end);
        }
        std::sort(spans.begin(), spans.end());
        std::size_t used = 0;
        for (const auto span : spans) {
            if (used && span.first <= spans[used - 1].second)
                spans[used - 1].second = std::max(spans[used - 1].second, span.second);
            else spans[used++] = span;
        }
        spans.resize(used);
        return spans;
    }

    Admission enqueue_atomic(DAGNode& node, const GlobalMemoryRequest& request) {
        if (downstream) throw std::invalid_argument("atomic RMW must be arbitrated at the shared LLC");
        if (atomics.size() >= static_cast<size_t>(inflight_limit)) return Admission::AtomicSlotsFull;
        auto admission = transaction_admission();
        if (admission != Admission::Accepted) return admission;
        auto spans = atomic_spans(request);
        auto matrix = atomic_ranges.find(request.key.matrix_id);
        if (matrix != atomic_ranges.end()) {
            const auto& index = matrix->second;
            for (const auto& span : spans) {
                auto next = index.lower_bound(span.first);
                if (next != index.end() && next->first < span.second) return Admission::AddressConflict;
                if (next != index.begin() && std::prev(next)->second > span.first) return Admission::AddressConflict;
            }
        }
        int token = next_fill_token--;
        if (!enqueue_transaction_key(token, request.key, false, request.bytes, false, request.ranges,
                                     false, fabric ? node.sm_id / source_cus_per_endpoint : endpoint))
            throw std::logic_error("atomic admission changed without intervening service");
        for (const auto& span : spans)
            atomic_ranges[request.key.matrix_id].emplace(span.first, span.second);
        atomics.emplace(token, AtomicRequest{&node, request, 0, 0, std::move(spans)});
        node.global_request_bytes += request.bytes;
        return Admission::Accepted;
    }

    void progress_atomics(std::vector<int>& completed, int cycle) {
        std::vector<int> result;
        for (int token : completed) {
            auto found = atomics.find(token);
            if (found == atomics.end()) { result.push_back(token); continue; }
            auto& state = found->second;
            if (state.phase == 0) {
                int elements = state.request.bytes / state.node->element_size_bytes();
                int rate = state.node->atomic_elements_per_cycle;
                atomic_service_ready = std::max(double(cycle), atomic_service_ready) + double(elements) / rate;
                state.ready = static_cast<int>(std::ceil(atomic_service_ready)) + state.node->atomic_tail_cycles;
                state.phase = 1;
                atomic_write_deadlines.emplace(state.ready, token);
            } else if (state.phase == 2) {
                result.push_back(state.node->id);
                auto matrix = atomic_ranges.find(state.request.key.matrix_id);
                if (matrix != atomic_ranges.end()) {
                    for (const auto& span : state.locked) matrix->second.erase(span.first);
                    if (matrix->second.empty()) atomic_ranges.erase(matrix);
                }
                atomics.erase(found);
            } else throw std::logic_error("unexpected atomic completion phase");
        }
        completed.swap(result);
        while (!atomic_write_deadlines.empty() && atomic_write_deadlines.begin()->first <= cycle) {
            atomic_ready_writes.insert(atomic_write_deadlines.begin()->second);
            atomic_write_deadlines.erase(atomic_write_deadlines.begin());
        }
        // Preserve the original ascending token order among all due writes.
        // No cache service occurs within this phase; capacity cannot recover
        // after a rejection until a later step.
        for (auto it = atomic_ready_writes.begin(); it != atomic_ready_writes.end();) {
            int token = *it;
            auto& state = atomics.at(token);
            const auto& request = state.request;
            if (!enqueue_transaction_key(token, request.key, true, request.bytes, false, request.ranges, false,
                                         fabric ? state.node->sm_id / source_cus_per_endpoint : endpoint)) break;
            state.phase = 2;
            state.node->global_request_bytes += request.bytes;
            it = atomic_ready_writes.erase(it);
        }
    }

    struct Fill { L2Cache* cache; LowerTransfer transfer; };
    std::unordered_map<int, Fill> fills;
    std::unordered_map<int, Transaction> fabric_transactions;
    std::deque<Transaction> fabric_ready_writes;
    std::vector<int> fabric_retired;
    std::unordered_map<CacheLineKey, std::map<int,CacheByteRanges>, CacheLineKeyHash> dirty_owners;
    void retire_fabric_transaction(int token) {
        fabric_retired.push_back(fabric_transactions.at(token).node_id);
        fabric_transactions.erase(token);
        --outstanding_requests;
    }
    std::deque<LowerTransfer> unsent;
    int next_fill_token = -1;
    std::int64_t total_credit = 0, write_credit = 0;
    std::deque<LowerTransfer> deferred_fills;
    std::optional<CacheLineKey> draining_victim;
    CacheByteRanges eviction_remaining;
    std::shared_ptr<WritebackBatch> draining_batch;
    bool writeback_blocked = false;
    int flow_cycle = 0, last_inflight_block = -1, last_ingress_block = -1;

    CacheByteRanges dirty_bytes(const CacheLineState& line) const {
        auto ranges = line.dirty_ranges;
        if (ranges.empty()) ranges.push_back({0,line_size_bytes});
        return ranges;
    }

    void issue_writeback(const CacheLineKey& key, CacheByteRanges ranges, int cycle,
                         const std::shared_ptr<WritebackBatch>& batch) {
        int bytes = cache_range_bytes(ranges);
        batch->pending_bytes += bytes;
        writeback_bytes += bytes;
        peak_writeback_bytes = std::max(peak_writeback_bytes, writeback_bytes);
        if (!fabric) {
            send_downstream({key,bytes,true,std::nullopt,false,std::move(ranges),true,batch},cycle);
            return;
        }
        int attributed = 0;
        for (const auto& [owner,owned] : dirty_owners.at(key)) {
            auto part = subtract_cache_ranges(ranges, subtract_cache_ranges(ranges,owned));
            int size = cache_range_bytes(part);
            if (!size) continue;
            attributed += size;
            send_downstream({key,size,true,std::nullopt,false,std::move(part),true,batch,owner},cycle);
        }
        if (attributed != bytes) throw std::logic_error("dirty writeback has unowned bytes");
    }

    void progress_eviction(int cycle) {
        if (!draining_victim) return;
        int available = writeback_limit_bytes - writeback_bytes;
        CacheByteRanges part;
        for (auto range : eviction_remaining) {
            int bytes = std::min(available,range.end-range.begin);
            if (!bytes) break;
            part.push_back({range.begin,range.begin+bytes});
            available -= bytes;
        }
        if (!part.empty()) {
            eviction_remaining = subtract_cache_ranges(eviction_remaining,part);
            issue_writeback(*draining_victim,std::move(part),cycle,draining_batch);
        }
        if (eviction_remaining.empty() && !draining_batch->pending_bytes) {
            auto it = cache.find(*draining_victim);
            lru_list.erase(it->second.lru_it);
            cache.erase(it);
            dirty_owners.erase(*draining_victim);
            draining_victim.reset();
            draining_batch.reset();
        }
    }

    bool ensure_space(const CacheLineKey& key, int cycle) {
        if (!effective_byte_fills || bypass_cache || !max_lines) return true;
        if (draining_victim && *draining_victim == key) {
            writeback_blocked = true;
            return false;
        }
        if (cache.count(key) || cache.size() < max_lines) return true;
        if (draining_victim) { writeback_blocked = true; return false; }
        auto victim = lru_list.back();
        auto it = cache.find(victim);
        if (it->second.dirty) {
            auto ranges = dirty_bytes(it->second);
            int bytes = cache_range_bytes(ranges);
            if (bytes > writeback_limit_bytes) {
                draining_victim = victim;
                draining_batch = std::make_shared<WritebackBatch>();
                eviction_remaining = std::move(ranges);
                progress_eviction(cycle);
                writeback_blocked = true;
                return false;
            }
            if (bytes > writeback_limit_bytes - writeback_bytes) {
                writeback_blocked = true;
                return false;
            }
            issue_writeback(victim,std::move(ranges),cycle,std::make_shared<WritebackBatch>());
        }
        lru_list.pop_back();
        cache.erase(it);
        dirty_owners.erase(victim);
        return true;
    }

    bool can_service_write(const Transaction& tx, int cycle) {
        if (!effective_byte_fills) return true;
        if (draining_victim && *draining_victim == tx.key) {
            writeback_blocked = true;
            return false;
        }
        if (write_miss == WriteMissPolicy::WriteThrough || write_miss == WriteMissPolicy::Forward) return true;
        return ensure_space(tx.key,cycle);
    }

    void service_read_fills(int cycle) {
        if (pending_read_fills.empty()) return;
        auto budget = fabric_read_bytes_per_cycle + fabric_read_credit;
        while (!pending_read_fills.empty() && pending_read_fills.front().bytes <= budget) {
            auto transfer = pending_read_fills.front();
            pending_read_fills.pop_front();
            budget -= transfer.bytes;
            finish_transfer(transfer, cycle);
        }
        // Credit only the waiting line. Idle cycles have no service to carry.
        fabric_read_credit = pending_read_fills.empty() ? 0 : budget;
    }

    void service(const Transaction& tx, int cycle, bool enabled) {
        if (!tx.is_write) {
            ++read_lookups;
            read_lookup_bytes += tx.bytes;
        }
        auto hit = cache.find(tx.key);
        const bool resident = enabled && hit != cache.end();
        if (tx.is_write && write_miss == WriteMissPolicy::WriteThrough) {
            if (resident) {
                int served = resident_write_bytes(hit->second, tx);
                hit_bytes += served;
                if (served) touch_lru(tx.key);
            }
            send_downstream({tx.key, tx.bytes, true, tx.node_id, false, tx.ranges, tx.writeback}, cycle);
            return;
        }
        if (tx.is_write && enabled && (write_miss == WriteMissPolicy::AllocateWrittenBytes ||
            (effective_byte_fills && (resident || write_miss == WriteMissPolicy::Allocate)))) {
            record_dirty_owner(tx);
            if (resident) hit_bytes += resident_write_bytes(hit->second, tx);
            insert_line(tx.key, true, cycle, request_ranges(tx));
            completion_queue.emplace_back(tx.node_id, cycle + hit_latency_cycles);
            return;
        }
        if (resident && (tx.is_write || covers_read(hit->second.partial, tx))) {
            hit_bytes += tx.bytes;
            if (!tx.is_write) {
                ++read_hits;
                read_hit_bytes += tx.bytes;
            }
            touch_lru(tx.key);
            hit->second.dirty |= tx.is_write;
            if (tx.is_write) record_dirty_owner(tx);
            completion_queue.emplace_back(tx.node_id, cycle + hit_latency_cycles);
            return;
        }
        if (tx.is_write && (!enabled || write_miss == WriteMissPolicy::Forward)) {
            send_downstream({tx.key, tx.bytes, true, tx.node_id, false, tx.ranges, tx.writeback}, cycle);
            return;
        }
        auto [it, inserted] = mshr.try_emplace(tx.key);
        auto& fill = it->second;
        if (!effective_byte_fills) {
            if (!inserted && !tx.is_write) ++read_merged_misses;
            fill.any_write |= tx.is_write;
            fill.waiting.push_back({tx.node_id, {}});
            if (inserted)
                send_downstream({tx.key, line_size_bytes, false, std::nullopt,
                                 tx.is_write || tx.write_allocate_fill}, cycle);
            return;
        }

        auto needed = request_ranges(tx);
        if (resident) {
            needed = subtract_cache_ranges(needed, hit->second.partial);
            int served = tx.bytes - cache_range_bytes(needed);
            hit_bytes += served;
            read_hit_bytes += served;
            if (served) touch_lru(tx.key);
        }
        auto new_ranges = subtract_cache_ranges(needed, fill.in_flight);
        int bytes = cache_range_bytes(new_ranges);
        if (bytes < cache_range_bytes(needed)) ++read_merged_misses;
        // A waiter owns its already-served bytes even if the cache line is
        // evicted before its remaining data returns.
        fill.waiting.push_back({tx.node_id, std::move(needed)});
        if (bytes) {
            fill.in_flight.insert(fill.in_flight.end(), new_ranges.begin(), new_ranges.end());
            merge_cache_ranges(fill.in_flight);
            send_downstream({tx.key, bytes, false, std::nullopt, tx.write_allocate_fill,
                             std::move(new_ranges)}, cycle);
        }
    }

    static CacheByteRanges request_ranges(const Transaction& tx) {
        return tx.ranges.empty() ? CacheByteRanges{{0, tx.bytes}} : tx.ranges;
    }
    void record_dirty_owner(const Transaction& tx) {
        if (!fabric) return;
        auto ranges = request_ranges(tx);
        auto& owners = dirty_owners[tx.key];
        for (auto& [owner,owned] : owners) owned = subtract_cache_ranges(owned,ranges);
        auto& owned = owners[tx.endpoint];
        owned.insert(owned.end(),ranges.begin(),ranges.end());
        merge_cache_ranges(owned);
    }

    int resident_write_bytes(const CacheLineState& line, const Transaction& write) const {
        if (!effective_byte_fills || line.partial.empty()) return write.bytes;
        return write.bytes - cache_range_bytes(subtract_cache_ranges(request_ranges(write), line.partial));
    }

    static bool covers_read(const CacheByteRanges& valid, const Transaction& read) {
        if (valid.empty()) return true;
        auto covered = [&](CacheByteRange requested) {
            return std::any_of(valid.begin(), valid.end(), [&](CacheByteRange span) {
                return span.begin <= requested.begin && span.end >= requested.end;
            });
        };
        if (read.ranges.empty()) return covered({0, read.bytes});
        return std::all_of(read.ranges.begin(), read.ranges.end(), covered);
    }

    void send_downstream(LowerTransfer transfer, int cycle) {
        downstream_bytes += transfer.bytes;
        (transfer.write ? downstream_write_bytes : downstream_read_bytes) += transfer.bytes;
        if (transfer.write_allocate_fill) downstream_write_allocate_read_bytes += transfer.bytes;
        if (transfer.writeback) downstream_writeback_bytes += transfer.bytes;
        if (downstream) unsent.push_back(std::move(transfer));
        else if (fabric && transfer.writeback) {
            // A dirty LLC eviction is a separate outbound data transfer. Attribute
            // it to the CE that last wrote each byte, sharing the same write budget.
            fabric->enqueue(transfer.endpoint,true,transfer.bytes,{},
                [this,transfer](int ready) { dram.enqueue(transfer,ready); });
        } else dram.enqueue(std::move(transfer), cycle);
    }

    void finish_transfer(const LowerTransfer& transfer, int cycle) {
        if (transfer.write) {
            if (effective_byte_fills && transfer.writeback && !transfer.acknowledge) {
                if (!transfer.writeback_batch || transfer.writeback_batch->pending_bytes < transfer.bytes ||
                    writeback_bytes < transfer.bytes)
                    throw std::logic_error("invalid writeback acknowledgement");
                writeback_bytes -= transfer.bytes;
                transfer.writeback_batch->pending_bytes -= transfer.bytes;
            }
            completed_downstream_write_bytes += transfer.bytes;
            last_downstream_write_cycle = cycle;
            if (transfer.writeback) {
                completed_downstream_writeback_bytes += transfer.bytes;
                last_downstream_writeback_cycle = cycle;
            }
            if (transfer.acknowledge) completion_queue.emplace_back(*transfer.acknowledge, cycle + hit_latency_cycles);
            return;
        }
        auto key = transfer.key;
        auto it = mshr.find(key);
        if (it == mshr.end()) return;
        auto& fill = it->second;
        if (!ensure_space(key,cycle)) {
            deferred_fills.push_back(transfer);
            return;
        }
        if (!bypass_cache && max_lines)
            insert_line(key, fill.any_write, cycle, transfer.ranges);
        auto& waiting = fill.waiting;
        if (effective_byte_fills) {
            fill.in_flight = subtract_cache_ranges(fill.in_flight, transfer.ranges);
            for (auto& waiter : waiting)
                waiter.remaining = subtract_cache_ranges(waiter.remaining, transfer.ranges);
        }
        waiting.erase(std::remove_if(waiting.begin(), waiting.end(), [&](const FillWaiter& waiter) {
            if (!waiter.remaining.empty()) return false;
            completion_queue.emplace_back(waiter.node_id, cycle + hit_latency_cycles);
            return true;
        }), waiting.end());
        if (waiting.empty() && fill.in_flight.empty()) mshr.erase(it);
    }
    int line_size_bytes;
    int hit_latency_cycles;
    int l2_bandwidth_bytes_per_cycle;
    int l2_write_bandwidth_bytes_per_cycle;
    int l2_queue_depth;
    bool bypass_cache;
    size_t max_lines;
    int fabric_read_bytes_per_cycle;
    bool effective_byte_fills;
    std::int64_t fabric_read_credit = 0;
    std::deque<LowerTransfer> pending_read_fills;

    std::list<CacheLineKey> lru_list;
    std::unordered_map<CacheLineKey, CacheLineState, CacheLineKeyHash> cache;
    std::unordered_map<CacheLineKey, MSHREntry, CacheLineKeyHash> mshr;
    std::deque<Transaction> l2_queue_read;
    std::deque<Transaction> l2_queue_write;
    std::vector<std::pair<int, int>> completion_queue;
    DRAMModel dram;
    std::vector<CacheLineKey> build_transaction_lines(const DAGNode& node) const {
        std::vector<CacheLineKey> lines;
        if (node.tile.empty()) {
            return lines;
        }

        int elem_bytes = node.element_size_bytes();
        int ndims = 0;
        std::int64_t strides[Tile::kMaxDims];
        compute_sram_address_params(node, elem_bytes, strides, ndims);

        std::unordered_set<std::uint64_t> seen;
        auto push_line = [&](std::uint64_t line_addr) {
            if (seen.insert(line_addr).second) {
                lines.push_back({node.matrix_id, line_addr});
            }
        };

        if (ndims <= 2 && node.lane_offsets.empty()) {
            auto ld = layout_is_row_major(node) ? strides[0] : strides[1];
            if (layout_is_row_major(node)) {
                int row_bytes = node.tile.c * elem_bytes;
                for (int r = 0; r < node.tile.r; ++r) {
                    std::uint64_t base_elem = static_cast<std::uint64_t>(node.tile.r_off + r) * ld +
                                              static_cast<std::uint64_t>(node.tile.c_off);
                    std::uint64_t base_addr = base_elem * static_cast<std::uint64_t>(elem_bytes);
                    std::uint64_t line_start = (base_addr / line_size_bytes) * line_size_bytes;
                    std::uint64_t offset = base_addr - line_start;
                    std::uint64_t total_bytes = offset + static_cast<std::uint64_t>(row_bytes);
                    int num_lines = static_cast<int>((total_bytes + line_size_bytes - 1) / line_size_bytes);
                    for (int i = 0; i < num_lines; ++i) {
                        push_line(line_start + static_cast<std::uint64_t>(i) * line_size_bytes);
                    }
                }
            } else {
                int col_bytes = node.tile.r * elem_bytes;
                for (int c = 0; c < node.tile.c; ++c) {
                    std::uint64_t base_elem = static_cast<std::uint64_t>(node.tile.c_off + c) * ld +
                                              static_cast<std::uint64_t>(node.tile.r_off);
                    std::uint64_t base_addr = base_elem * static_cast<std::uint64_t>(elem_bytes);
                    std::uint64_t line_start = (base_addr / line_size_bytes) * line_size_bytes;
                    std::uint64_t offset = base_addr - line_start;
                    std::uint64_t total_bytes = offset + static_cast<std::uint64_t>(col_bytes);
                    int num_lines = static_cast<int>((total_bytes + line_size_bytes - 1) / line_size_bytes);
                    for (int i = 0; i < num_lines; ++i) {
                        push_line(line_start + static_cast<std::uint64_t>(i) * line_size_bytes);
                    }
                }
            }
        } else {
            int total_elements = tile_total_elements(node.tile);
            for (int linear = 0; linear < total_elements; ++linear) {
                std::uint64_t addr = compute_sram_element_addr(node, linear, elem_bytes, strides, ndims);
                std::uint64_t line_addr = (addr / line_size_bytes) * line_size_bytes;
                push_line(line_addr);
            }
        }
        return lines;
    }


    std::uint64_t calculate_base_address(const DAGNode& node) const {
        int elem_bytes = node.element_size_bytes();
        if (!node.lane_offsets.empty())
            return static_cast<std::uint64_t>(node.lane_offsets.front()) * elem_bytes;
        int ndims = 0;
        std::int64_t strides[Tile::kMaxDims];
        compute_sram_address_params(node, elem_bytes, strides, ndims);
        std::uint64_t base_element = 0;
        for (int i = 0; i < ndims; ++i) {
            base_element += static_cast<std::uint64_t>(node.tile.off(i)) *
                            static_cast<std::uint64_t>(strides[i]);
        }
        return base_element * static_cast<std::uint64_t>(elem_bytes);
    }

    void touch_lru(const CacheLineKey& key) {
        auto it = cache.find(key);
        if (it == cache.end()) return;
        lru_list.erase(it->second.lru_it);
        lru_list.push_front(key);
        it->second.lru_it = lru_list.begin();
    }

    void insert_line(const CacheLineKey& key, bool dirty, int current_cycle, CacheByteRanges valid = {}) {
        auto mark_full_line = [&](CacheByteRanges& ranges) {
            if (ranges.size() == 1 && ranges.front().begin == 0 && ranges.front().end == line_size_bytes)
                ranges.clear();
        };
        auto add_dirty_ranges = [&](CacheByteRanges& ranges) {
            if (effective_byte_fills && dirty) {
                ranges.insert(ranges.end(), valid.begin(), valid.end());
                merge_cache_ranges(ranges);
            }
        };
        auto it = cache.find(key);
        if (it != cache.end()) {
            it->second.dirty = it->second.dirty || dirty;
            add_dirty_ranges(it->second.dirty_ranges);
            auto& partial = it->second.partial;
            if (valid.empty()) partial.clear();
            else if (!partial.empty()) {
                partial.insert(partial.end(), valid.begin(), valid.end());
                merge_cache_ranges(partial);
                mark_full_line(partial);
            }
            touch_lru(key);
            return;
        }

        if (cache.size() >= max_lines && !lru_list.empty()) {
            CacheLineKey victim = lru_list.back();
            lru_list.pop_back();
            auto victim_it = cache.find(victim);
            if (victim_it != cache.end()) {
                if (victim_it->second.dirty) {
                    auto partial = effective_byte_fills ? std::move(victim_it->second.dirty_ranges)
                                                       : std::move(victim_it->second.partial);
                    int bytes = partial.empty() ? line_size_bytes : cache_range_bytes(partial);
                    send_downstream({victim, bytes, true, std::nullopt, false, std::move(partial), true},
                                     current_cycle);
                }
                cache.erase(victim_it);
            }
        }

        lru_list.push_front(key);
        CacheByteRanges dirty_ranges;
        add_dirty_ranges(dirty_ranges);
        mark_full_line(valid);
        cache.emplace(key, CacheLineState{dirty, lru_list.begin(), std::move(valid), std::move(dirty_ranges)});
    }


};

} // namespace GTSim

#endif // MEMORY_H
