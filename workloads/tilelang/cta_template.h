#pragma once
#include "memory.h"
#include <array>
#include <istream>
#include <limits>
#include <map>
#include <memory>

namespace GTSim {

inline std::int64_t checked_address_add(std::int64_t a, std::int64_t b) {
    const auto lo = std::numeric_limits<std::int64_t>::min();
    const auto hi = std::numeric_limits<std::int64_t>::max();
    if ((b > 0 && a > hi-b) || (b < 0 && a < lo-b))
        throw std::invalid_argument("CTA translation overflows address");
    return a+b;
}

inline std::int64_t checked_address_scale(std::int64_t value, std::int64_t count) {
    if (count < 0 || (count && (value > std::numeric_limits<std::int64_t>::max()/count ||
                               value < std::numeric_limits<std::int64_t>::min()/count)))
        throw std::invalid_argument("CTA translation overflows address");
    return value*count;
}

inline bool global_transfer(const DAGNode& node) {
    const auto* transfer = std::get_if<TransferWork>(&node.work);
    if (!transfer) return false;
    switch (transfer->path) {
        case OpType::LD_DRAM2REG: case OpType::ST_REG2DRAM:
        case OpType::CP_DRAM2SRAM: case OpType::CP_DRAM2SRAM_TMA:
        case OpType::CP_SRAM2DRAM: case OpType::CP_SRAM2DRAM_TMA: return true;
        default: return false;
    }
}

// Templates contain pre-binding node descriptions only. Never clone live FU,
// scheduler, memory or dependency state. Simulation still visits every instance.
inline void expand_cta_template(std::istream& in, DAG& dag, int blocks,
                                std::vector<std::string>& details) {
    int nx, ny, nz, swizzle, translations;
    if (!(in >> nx >> ny >> nz >> swizzle >> translations) || nx<=0 || ny<=0 || nz<=0 ||
        swizzle<0 || translations<0 ||
        std::int64_t(nx)*ny > blocks || std::int64_t(nx)*ny*nz != blocks)
        throw std::invalid_argument("invalid CTA template launch");
    std::map<int,std::array<std::int64_t,3>> shifts;
    for (int i=0;i<translations;++i) {
        std::string tag;
        int tensor;
        std::array<std::int64_t,3> shift;
        if (!(in >> tag >> tensor >> shift[0] >> shift[1] >> shift[2]) || tag!="translate" ||
            tensor<0 || !shifts.emplace(tensor,shift).second)
            throw std::invalid_argument("invalid CTA template translation");
    }
    const auto count = dag.nodes.size();
    if (count > std::size_t(std::numeric_limits<int>::max()/blocks))
        throw std::invalid_argument("CTA template exceeds node ID range");
    for (const auto* node : dag.nodes) {
        if (node->thread_block_id != 0 ||
            (global_transfer(*node) && !shifts.count(node->matrix_id)))
            throw std::invalid_argument("incomplete CTA template address mapping");
    }
    dag.nodes.reserve(count*blocks);
    details.reserve(count*blocks);
    for (int block=1;block<blocks;++block) {
        int z=block/(nx*ny), linear=block%(nx*ny), x=linear%nx, y=linear/nx;
        if (swizzle) {
            const auto panel=linear/(std::int64_t(nx)*swizzle);
            const auto within=linear%(std::int64_t(nx)*swizzle);
            int height=std::min(swizzle,ny-int(panel)*swizzle);
            x=within/height;
            y=within%height+int(panel)*swizzle;
            if (panel%2) x=nx-1-x;
        }
        int base=static_cast<int>(count)*block;
        for (std::size_t i=0;i<count;++i) {
            const auto& prototype=*dag.nodes[i];
            auto node=std::make_unique<DAGNode>(prototype);
            node->id=base+static_cast<int>(i);
            node->name=prototype.name.substr(0,prototype.name.rfind('_')+1)+std::to_string(node->id);
            node->thread_block_id=block;
            for (auto& from : node->depends_on) from+=base;
            for (auto& from : node->issue_depends_on) from+=base;
            for (auto& edge : node->event_edges) edge.target+=base;
            if (global_transfer(*node)) {
                const auto& shift=shifts.at(node->matrix_id);
                auto bytes=checked_address_add(checked_address_scale(shift[0],x),
                           checked_address_add(checked_address_scale(shift[1],y), checked_address_scale(shift[2],z)));
                int size=node->element_size_bytes();
                if (bytes%size) throw std::invalid_argument("unaligned CTA translation");
                auto delta=bytes/size;
                auto relocate=[delta](std::int64_t value) {
                    auto result=checked_address_add(value,delta);
                    if (result<0) throw std::invalid_argument("negative translated address");
                    return result;
                };
                if (!node->lane_offsets.empty()) {
                    for (auto& lane : node->lane_offsets) lane=relocate(lane);
                } else {
                    auto stride=node->matrix_leading_dim;
                    if (stride<=0) throw std::invalid_argument("invalid template rectangle stride");
                    // AIU rectangles are canonical (column < pitch). Preserve
                    // row/column representation as well as physical addresses.
                    auto start=relocate(checked_address_add(
                        checked_address_scale(stride,node->tile.r_off), node->tile.c_off));
                    node->tile=Tile(start/stride,start%stride,node->tile.r,node->tile.c);
                }
                transfer_end_byte(*node); // Validate translated ranges, not just the prototype.
            }
            details.push_back(details[i]);
            dag.add_node(node.release());
        }
    }
}
} // namespace GTSim
