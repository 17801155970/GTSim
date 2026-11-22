#include "gemm_ppu15.h"
#include "ppu15_isa.h"
#include <array>
#include <limits>

using namespace GTSim;

std::unique_ptr<DAG> build_gemm_ppu15(int m, int n, int k, int register_bytes) {
    using Mma = ppu15::Bf16Mma;
    constexpr int bm = 64, bn = 64, bk = 32, stages = 2;
    constexpr int consumers = bm / Mma::m, columns = bn / Mma::n;
    constexpr int block_tsm_bytes = stages * (bm * bk + bk * bn) * 2;
    if (m <= 0 || n <= 0 || k <= 0 || m % bm || n % bn || k % bk)
        throw std::invalid_argument("PPU 1.5 GEMM requires positive multiples of M=64, N=64, K=32");
    if (register_bytes < bm * bn * 4)
        throw std::invalid_argument("gemm_register_bytes_per_block must cover 16384 bytes of FP32 accumulators");

    auto blocks = std::int64_t(m / bm) * (n / bn);
    // Per consumer and inner K: one A read, one B read and one MMA per output column fragment.
    constexpr int nodes_per_step = 2 + consumers * (bk / Mma::k) * (1 + 2 * columns);
    auto nodes_per_block = std::int64_t(k / bk) * nodes_per_step + 2 * consumers;
    if (blocks > std::numeric_limits<int>::max() / nodes_per_block)
        throw std::invalid_argument("PPU GEMM exceeds the simulator's node ID range");

    auto dag = std::make_unique<DAG>();
    for (int block = 0; block < blocks; ++block) {
        int row = (block / (n / bn)) * bm;
        int col = (block % (n / bn)) * bn;
        dag->block_resources[block] = {consumers + 1, register_bytes, block_tsm_bytes};
        std::array<std::array<int, columns>, consumers> accumulators;
        for (auto& warp : accumulators) warp.fill(-1);
        // Each AIU destination can be overwritten after all reads of that operand have retired.
        std::array<std::array<std::vector<int>, 2>, stages> slot_readers;
        auto node = [&](const std::string& op, OperationWork work, int warp, Tile tile,
                        DataType type, const std::vector<int>& deps) {
            int id = static_cast<int>(dag->nodes.size());
            auto* result = new DAGNode(id, op + "_" + std::to_string(id), op,
                                       std::move(work), warp, tile, type, deps);
            result->thread_block_id = block;
            dag->add_node(result);
            return result;
        };

        for (int base_k = 0; base_k < k; base_k += bk) {
            int stage = (base_k / bk) % stages;
            auto& readers = slot_readers[stage];
            auto load = [&](Tile tile, int tensor, int stride) {
                auto* copy = node("ppu15.aiu_load", TransferWork{OpType::CP_DRAM2SRAM_TMA},
                                  consumers, tile, DataType::BF16, readers[tensor]);
                copy->matrix_id = tensor;
                copy->matrix_leading_dim = stride;
                readers[tensor].clear();
                return copy->id;
            };
            int a = load(Tile(row, base_k, bm, bk), 0, k);
            int b = load(Tile(base_k, col, bk, bn), 1, n);
            auto fragment_load = [&](int warp, int tensor, Tile tile, int copy) {
                auto* read = node("ppu15.tsm_fragment_load", TransferWork{OpType::LD_SRAM2REG},
                                  warp, tile, DataType::BF16, {copy});
                read->layout = Layout::Swizzled;
                read->matrix_id = 3 + stage * 2 + tensor;
                read->matrix_leading_dim = tensor == 0 ? bk : bn;
                readers[tensor].push_back(read->id);
                return read->id;
            };

            for (int warp = 0; warp < consumers; ++warp) {
                int local_row = warp * Mma::m;
                auto& last_mma = accumulators[warp];
                for (int inner_k = 0; inner_k < bk; inner_k += Mma::k) {
                    int read_a = fragment_load(warp, 0, Tile(local_row, inner_k, Mma::m, Mma::k), a);
                    for (int column = 0; column < columns; ++column) {
                        int local_col = column * Mma::n;
                        int read_b = fragment_load(warp, 1, Tile(inner_k, local_col, Mma::k, Mma::n), b);
                        std::vector<int> deps{read_a, read_b};
                        if (last_mma[column] >= 0) {
                            // Reuse one A register fragment and one B fragment per column.
                            dag->add_event_dependency(last_mma[column], NodeEvent::OperandsRead, read_a);
                            dag->add_event_dependency(last_mma[column], NodeEvent::OperandsRead, read_b);
                            deps.push_back(last_mma[column]);
                        }
                        Tile output(row + local_row, col + local_col, Mma::m, Mma::n);
                        auto* mma = node(Mma::mnemonic, MatrixWork{Mma::m, Mma::n, Mma::k,
                                         DataType::BF16, DataType::FP32, 0, 1}, warp, output, DataType::FP32, deps);
                        mma->matrix_id = 2;
                        last_mma[column] = mma->id;
                    }
                }
            }
        }
        for (int warp = 0; warp < consumers; ++warp) {
            Tile output(row + warp * Mma::m, col, Mma::m, bn);
            const auto& final_mmas = accumulators[warp];
            auto* cast = node("ppu15.cast_bf16", VectorWork{Mma::m * bn}, warp, output,
                              DataType::FP32, {final_mmas.begin(), final_mmas.end()});
            auto* store = node("ppu15.store", TransferWork{OpType::ST_REG2DRAM}, warp, output,
                               DataType::BF16, {cast->id});
            store->matrix_id = 2;
            store->matrix_leading_dim = n;
        }
    }
    return dag;
}
