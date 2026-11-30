#include "gemm_h100.h"
#include "gemm_ppu15.h"
#include "ppu15_isa.h"
#include "simulator.h"
#include "device_profile.h"
#include <sstream>
#include <stdexcept>

using namespace GTSim;

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static SimulatorConfig profile() {
    auto cfg = make_h100_sxm_config();
    cfg.architecture.name = "portability fixture";
    cfg.num_sms = 1;
    cfg.max_concurrent_blocks_per_sm = 4;
    cfg.architecture.schedulers_per_cu = 2;
    cfg.silence_mode = true;
    cfg.tma_setup_latency_cycles = 3;
    cfg.tma_issue_rate_bytes_per_cycle = 16;
    cfg.tma_issue_interval_cycles = 4;
    auto& ops = cfg.architecture.instructions;
    cfg.architecture.pipelines["VectorALU"] = {8,8,1};
    ops["vec"] = {OpType::COMPUTE, "VectorALU", 1, 3, 13, 2, 8};
    ops["matrix"] = {OpType::MMA, "Tensor", 1, 4, 12, 1, 0, 8, 8, 16};
    return cfg;
}

static DAGNode* add(DAG& dag, const std::string& op, OperationWork work, int warp,
                    Tile tile = Tile(0, 0, 1, 8), int block = 0) {
    int id = static_cast<int>(dag.nodes.size());
    auto* node = new DAGNode(id, "trace-" + std::to_string(id), op, work, warp, tile, DataType::FP16);
    node->thread_block_id = block;
    dag.add_node(node);
    return node;
}

static void run(Simulator& sim) {
    std::ostringstream output;
    sim.output_stream = &output;
    bool done = sim.run(20000, false);
    sim.output_stream = &std::cout;
    check(done, "kernel timed out");
    check(sim.completed_node_count == sim.dag->nodes.size(), "node completed more than once");
}

static void timing() {
    auto cfg = profile();
    DAG dag;
    auto* a = add(dag, "vec", VectorWork{8}, 0);
    auto* b = add(dag, "vec", VectorWork{8}, 0);
    auto* c = add(dag, "vec", VectorWork{8}, 0);
    auto* tail = add(dag, "vec", VectorWork{9, 1, 9}, 0, Tile(0,0,1,9));
    tail->depends_on = {c->id};
    Simulator sim(&dag, cfg);
    run(sim);
    check(b->start == a->start + 3 && c->end == a->start + 2*3 + 13, "II/L timing");
    check(tail->start == c->end + 1 && tail->total_transactions == 2, "odd reduction tail");
    Pipeline pipe("test", 0, 1, 1);
    pipe.issue_node(1, 0, 0, 1, 9);
    pipe.issue_node(2, 0, 1, 1, 2);
    check(pipe.step(3).at(0).first == 2 && pipe.step(9).at(0).first == 1, "completion ordering");
}

static int issue_gap(const std::string& kind, int instances) {
    auto cfg = profile();
    cfg.architecture.fu_instances[kind] = instances;
    DAG dag;
    for (int warp = 0; warp < 2; ++warp) {
        if (kind == "VectorALU") add(dag, "vec", VectorWork{8}, warp);
        if (kind == "Tensor") add(dag, "matrix", MatrixWork{8,8,16,DataType::FP16,DataType::FP32}, warp);
        if (kind == "CopyCommand") add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, warp);
    }
    Simulator sim(&dag, cfg);
    run(sim);
    return dag.nodes[1]->start - dag.nodes[0]->start;
}

static void placement() {
    for (int shared : {16, 48}) {
        auto cfg = profile();
        cfg.num_sms = 2;
        cfg.architecture.capacity = {4,64,64};
        DAG dag;
        for (int tb = 0; tb < 3; ++tb) {
            add(dag, "vec", VectorWork{8}, 1000000, Tile(0,0,1,8), tb);
            dag.block_resources[tb] = {1,8,shared};
        }
        Simulator sim(&dag, cfg);
        check(sim.simulated_gpu->sms[0]->resident_tb_ids.size() == (shared == 16 ? 2u : 1u),
              "resource admission");
        check(sim.node_id_to_sm == std::vector<int>({0,1,0}), "unique block owners");
        check(sim.node_id_to_sp[0]->sp_scheduler->scheduler_warp_num == (shared == 16 ? 2 : 1), "compact warp state");
        run(sim);
        for (auto* cu : sim.simulated_gpu->sms)
            check(cu->resident_tb_ids.empty() && cu->used.shared_bytes == 0 && cu->used.warps == 0 &&
                  cu->used.register_bytes == 0, "retirement leaked resources");
    }
}

static int reuse_cycle(int result_latency, int copy_setup, bool barrier) {
    auto cfg = profile();
    cfg.tma_setup_latency_cycles = copy_setup;
    cfg.architecture.instructions.at("vec").result_latency = result_latency;
    DAG dag;
    DAGNode* loads[3];
    DAGNode* consumers[3][2];
    for (int k = 0; k < 3; ++k) {
        loads[k] = add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 2);
        for (int w = 0; w < 2; ++w) {
            consumers[k][w] = add(dag, "vec", VectorWork{8}, w);
            dag.add_event_dependency(loads[k]->id, NodeEvent::ResultReady, consumers[k][w]->id);
        }
    }
    DAGNode* fence = nullptr;
    if (barrier) fence = add(dag, "barrier", {}, 1);
    for (auto* consumer : consumers[0])
        dag.add_event_dependency(consumer->id, barrier ? NodeEvent::ResultReady : NodeEvent::OperandsRead,
                                 barrier ? fence->id : loads[2]->id);
    if (barrier) loads[2]->depends_on.push_back(fence->id);
    auto* store = add(dag, "st.reg2dram", TransferWork{OpType::ST_REG2DRAM}, 0);
    store->depends_on = {consumers[2][0]->id, consumers[2][1]->id};
    Simulator sim(&dag, cfg);
    run(sim);
    for (auto* consumer : consumers[0]) {
        check(consumer->start > loads[0]->end, "read before visibility");
        check(loads[2]->start > consumer->event_cycles[static_cast<int>(NodeEvent::OperandsRead)],
              "overwriting a live input");
    }
    check(loads[0]->start < loads[0]->tma_issue_complete_cycle &&
          loads[0]->tma_issue_complete_cycle < loads[0]->end, "copy milestones");
    if (barrier) check(loads[2]->start > fence->end, "barrier completion");
    return loads[2]->start;
}

static void cache_paths() {
    for (int cus : {1,2}) {
        auto cfg = profile();
        cfg.num_sms = 2;
        cfg.architecture.local_cache = {cus,1024,128,128,2,1};
        cfg.architecture.paths[OpType::LD_DRAM2REG].segment_bytes = 16;
        DAG dag;
        auto* copy = add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 0);
        auto* read = add(dag, "ld.dram2reg", TransferWork{OpType::LD_DRAM2REG}, 0, Tile(0,7,1,2),1);
        read->depends_on = {copy->id};
        Simulator sim(&dag, cfg);
        run(sim);
        auto* cache = sim.simulated_gpu->cache_by_cu[1];
        check(cache->get_total_transaction_count(*read) == 2, "unaligned four-byte load");
        check(cache->hit_bytes == (cus == 2 ? 32u : 16u) || (cus == 1 && cache->hit_bytes == 0),
              "cache hit accounting");
        check(sim.simulated_gpu->l2->request_bytes == (cus == 2 ? 128u : 256u), "shared/private cache path");
        check(sim.simulated_gpu->l2->downstream_bytes == 128, "LLC hit incorrectly reached DRAM");
    }
}

static void gemm_coverage() {
    for (int k : {64,128}) {
        std::unique_ptr<DAG> dag(build_gemm_h100(256,2560,k,3));
        std::map<std::tuple<int,int,int>,int> tiles;
        for (auto* n : dag->nodes) {
            if (n->op == "wgmma.m64n64k16" && n->warp_id % 4 == 0)
                ++tiles[{n->tile.r_off/128,n->tile.c_off/256, n->tile.r_off%128}];
        }
        check(tiles.size() == 40, "GEMM output outside valid extent");
        for (int m = 0; m < 2; ++m)
            for (int n = 0; n < 10; ++n)
                for (int half : {0,64})
                    check(tiles.at({m,n,half}) == k/4, "missing or repeated GEMM tile");
    }
    for (int m : {1,129}) {
        try { std::unique_ptr<DAG> bad(build_gemm_h100(m,256,64,1)); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("unsupported GEMM tail accepted");
    }
}

static void instruction_validation() {
    for (int which = 0; which < 3; ++which) {
        auto cfg = profile();
        DAG dag;
        if (which == 0) add(dag, "vec.typo", VectorWork{8}, 0);
        if (which == 1) add(dag, "matrix", MatrixWork{8,8,7,DataType::FP16,DataType::FP32}, 0);
        if (which == 2) {
            cfg.architecture.instructions.at("vec").types = {DataType::BF16};
            add(dag, "vec", VectorWork{8}, 0);
        }
        try { Simulator sim(&dag, cfg); }
        catch (const std::invalid_argument& e) {
            check(std::string(e.what()).find("portability fixture: node 0") == 0, "diagnostic context");
            continue;
        }
        throw std::runtime_error("invalid instruction accepted");
    }
}

static int grouped_matrix(int k_step) {
    auto cfg = profile();
    auto& model = cfg.architecture.instructions.at("matrix");
    model.participants = 2;
    model.k = k_step;
    DAG dag;
    for (int step = 0; step < 32/k_step; ++step)
        for (int warp = 0; warp < 2; ++warp)
            add(dag, "matrix", MatrixWork{8,8,k_step,DataType::FP16,DataType::FP32}, warp)->collective_id = step;
    Simulator sim(&dag, cfg);
    run(sim);
    for (size_t i = 0; i < dag.nodes.size(); i += 2)
        check(dag.nodes[i]->start == dag.nodes[i+1]->start, "torn cooperative issue");
    return dag.nodes.back()->end - dag.nodes.front()->start;
}

static int copy_span(int elements) {
    auto cfg = profile();
    DAG dag;
    auto* load = add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 0,
                     Tile(0,0,1,elements));
    Simulator sim(&dag, cfg);
    run(sim);
    check(load->total_transactions == elements/64, "copy transaction count");
    return load->tma_issue_complete_cycle - load->start;
}

static void strided_and_bypass() {
    auto cfg = profile();
    cfg.architecture.local_cache = {1,1024,128,128,2,2};
    cfg.architecture.paths[OpType::LD_DRAM2REG] = {4,8,2,2,16,true};
    DAG dag;
    auto* load = add(dag,"ld.dram2reg",TransferWork{OpType::LD_DRAM2REG},0,Tile(0,0,2,2));
    load->set_matrix_strides({64,1});
    Simulator sim(&dag,cfg);
    run(sim);
    auto* device = sim.simulated_gpu->l2;
    check(device->get_total_transaction_count(*load) == 2 && device->request_bytes == 32 &&
          device->downstream_bytes == 256 && sim.simulated_gpu->local_caches[0]->request_bytes == 0,
          "strided access or bypass");
}

// Test backpressure independently of cache hits: both already-issued requests
// target either the very same one-entry queue or distinct CU-local queues.
static void queue_contention(int cus, bool shared) {
    auto cfg = profile();
    cfg.num_sms = 2;
    cfg.architecture.local_cache = {cus,1024,128,128,2,1};
    DAG dag;
    Simulator sim(&dag,cfg);
    auto& ports = sim.simulated_gpu->cache_by_cu;
    check(ports[0]->enqueue_transaction_key(0,{0,0},false), "first admission");
    check(ports[1]->enqueue_transaction_key(1,{0,128},false) == !shared, "cache queue sharing");
    if (shared) {
        ports[0]->step(1);
        check(ports[1]->enqueue_transaction_key(1,{0,128},false), "cache retry after backpressure");
    }
}
static void rejected(DAG& dag, const SimulatorConfig& cfg, std::string field) {
    try { Simulator sim(&dag, cfg); }
    catch (const std::invalid_argument& error) {
        auto message = std::string(error.what());
        check(message.find(cfg.architecture.name) != std::string::npos &&
              message.find(field) != std::string::npos, "unexpected diagnostic: " + message);
        return;
    }
    throw std::runtime_error("expected preflight rejection for " + field);
}

static void dynamic_collectives() {
    auto cfg = profile();
    cfg.architecture.instructions.at("matrix").participants = 2;
    DAG dag;
    auto* gate = add(dag, "barrier", {}, 2);
    gate->setup_latency = 41;
    DAGNode* nodes[2][2];
    for (int g = 0; g < 2; ++g) {
        for (int w = 0; w < 2; ++w) {
            auto* n = add(dag, "matrix", MatrixWork{8,8,16,DataType::FP16,DataType::FP32},
                          w, Tile(0, g*8, 1, 8));
            n->collective_id = 10 + g;
            if (w != g) n->depends_on = {gate->id};
            nodes[g][w] = n;
        }
    }
    Simulator sim(&dag, cfg);
    run(sim);
    for (auto& group : nodes)
        check(group[0]->start == group[1]->start && group[0]->start > gate->end, "crossed collectives");
    check(std::min(nodes[0][0]->start,nodes[1][0]->start) == 43, "late collective issue");
    std::cout << "gate=" << gate->end << " A=" << nodes[0][0]->start << ',' << nodes[0][1]->start
              << " B=" << nodes[1][0]->start << ',' << nodes[1][1]->start << '\n';
    for (int copies : {1,2}) {
        DAG bad;
        for (int i=0; i<copies; ++i)
            add(bad,"matrix",MatrixWork{8,8,16,DataType::FP16,DataType::FP32},0)->collective_id = 17;
        rejected(bad,cfg,"collective 17");
    }
}

static void write_miss_policy() {
    for (auto path : {OpType::ST_REG2DRAM, OpType::CP_SRAM2DRAM_TMA}) {
        for (auto policy : {WriteMissPolicy::Allocate, WriteMissPolicy::Forward}) {
            auto cfg = profile();
            cfg.l2_cache_size_bytes = 128;
            cfg.architecture.device_write_miss = policy;
            cfg.architecture.paths[path].segment_bytes = 16;
            DAG dag;
            auto* store = add(dag, path == OpType::ST_REG2DRAM ? "st.reg2dram" : "cp.sram2dram_tma",
                              TransferWork{path}, 0);
            auto* read = add(dag,"ld.dram2reg",TransferWork{OpType::LD_DRAM2REG},0);
            auto* evict = add(dag,"ld.dram2reg",TransferWork{OpType::LD_DRAM2REG},0,Tile(0,64,1,8));
            read->depends_on = {store->id};
            evict->depends_on = {read->id};
            Simulator sim(&dag,cfg);
            auto* cache = sim.simulated_gpu->l2;
            while (!store->finished && sim.cycle < 5000) sim.step();
            const bool allocate = policy == WriteMissPolicy::Allocate;
            check(store->finished && cache->downstream_read_bytes == (allocate ? 128u : 0u) &&
                  cache->downstream_write_bytes == (allocate ? 0u : 16u), "cold store traffic");
            run(sim);
            check(cache->hit_bytes == (allocate ? 128u : 0u) && cache->downstream_read_bytes == 256 &&
                  cache->downstream_write_bytes == (allocate ? 128u : 16u), "read-back/eviction traffic");
            std::cout << store->op << (allocate ? " allocate" : " forward") << " hit/read/write="
                      << cache->hit_bytes << '/' << cache->downstream_read_bytes << '/'
                      << cache->downstream_write_bytes << '\n';
        }
    }
    // A narrow write can pass both queues. Its acknowledgement has to return
    // through the requesting cache token before the original node completes.
    auto cfg = profile();
    cfg.architecture.local_cache = {1,128,128,128,2,1};
    cfg.architecture.local_write_miss = WriteMissPolicy::Forward;
    cfg.l2_bypass_cache = true;
    cfg.architecture.paths[OpType::ST_REG2DRAM].segment_bytes = 16;
    DAG dag;
    add(dag,"st.reg2dram",TransferWork{OpType::ST_REG2DRAM},0);
    Simulator sim(&dag,cfg);
    run(sim);
    for (auto* cache : {sim.simulated_gpu->local_caches[0].get(), sim.simulated_gpu->l2})
        check(cache->downstream_write_bytes == 16 && cache->downstream_read_bytes == 0,
              "forwarded write lost direction/width across cache levels");

}

static void cache_byte_budget() {
    for (int rate : {64,96,128,192,256}) {
        for (int mode = 0; mode < 3; ++mode) {
            int write_rate = mode == 2 ? rate / 2 : rate;
            L2Cache cache(0,128,1,rate,write_rate,2048,true,1024,1,1000,1000);
            for (int i = 0; i < 1024; ++i)
                check(cache.enqueue_transaction_key(i,{0,128ULL*i}, mode == 1 || (mode == 2 && i % 2)),
                      "cache fixture failed enqueue");
            for (int cycle = 0; cycle < 256; ++cycle) cache.step(cycle);
            check(cache.downstream_bytes == static_cast<std::uint64_t>(rate * 256), "fractional cache bandwidth lost credit");
            if (mode == 2)
                check(cache.downstream_write_bytes == static_cast<std::uint64_t>(write_rate * 256),
                      "mixed cache traffic exceeded or lost write credit");
        }
    }
    L2Cache idle(0,128,1,96,96,8,true,1024,1,1000,1000);
    for (int cycle = 0; cycle < 32; ++cycle) idle.step(cycle);
    idle.enqueue_transaction_key(0,{0,0},false);
    idle.step(32);
    check(idle.downstream_bytes == 0, "idle cache stored budget");
    idle.step(33);
    check(idle.downstream_bytes == 128, "cache dropped queued credit");
    L2Cache mixed(0,128,1,64,32,2048,true,1024,1,1000,1000);
    for (int i = 0; i < 256; ++i) {
        mixed.enqueue_transaction_key(i,{0,128ULL*i},false,16);
        mixed.enqueue_transaction_key(i+256,{1,128ULL*i},true,128);
    }
    for (int cycle = 0; cycle < 64; ++cycle) mixed.step(cycle);
    check(mixed.downstream_write_bytes >= 15*128 && mixed.downstream_bytes >= 63*64,
          "short reads starved full-line writes");
}

static void local_cache_fabric(int fill_bytes) {
    const bool effective = fill_bytes < 128;
    for (int rate : {0, fill_bytes / 2, 2 * fill_bytes}) {
        L2Cache llc(4096,128,1,4096,4096,32,false,4096,1,1000,1000,0,effective);
        L2Cache first(1024,128,1,1024,256,16,false,4096,1,1000,1000,rate,effective);
        L2Cache second(1024,128,1,1024,256,16,false,4096,1,1000,1000,rate,effective);
        first.downstream = second.downstream = &llc;
        for (int line = 0; line < 4; ++line) {
            check(first.enqueue_transaction_key(line,{0,128ULL*line},false,fill_bytes), "first CE enqueue");
            check(second.enqueue_transaction_key(5+line,{1,128ULL*line},false,fill_bytes), "second CE enqueue");
        }
        check(first.enqueue_transaction_key(4,{0,0},false,fill_bytes), "duplicate read enqueue");

        std::vector<int> returned(10,-1);
        auto step = [&](int cycle) {
            auto completed = llc.step(cycle);
            llc.deliver_fills(completed, cycle);
            for (auto* cache : {&first,&second})
                for (int id : cache->step(cycle)) {
                    check(returned.at(id) < 0, "duplicate completion");
                    returned[id] = cycle;
                }
        };
        for (int cycle = 0; cycle < 16; ++cycle) step(cycle);
        check(returned[0] >= 0 && returned[0] == returned[4], "merged read consumed extra fabric bandwidth");
        for (int line = 0; line < 4; ++line) {
            int span = rate == fill_bytes / 2 ? 2 * line : rate == 2 * fill_bytes ? line / 2 : 0;
            check(returned[line] == returned[0] + span, "read fills ignored the CE fabric budget");
            check(returned[5+line] == returned[line], "CEs did not have independent fabric budgets");
        }
        check(first.enqueue_transaction_key(9,{0,0},false,fill_bytes), "warm read enqueue");
        step(16);
        step(17);
        check(returned[9] == 17 && first.hit_bytes == static_cast<unsigned>(fill_bytes),
              "L2 hit was limited by fabric fill bandwidth");
        const auto ce_bytes = std::uint64_t{4} * fill_bytes;
        check(first.downstream_read_bytes == ce_bytes && second.downstream_read_bytes == ce_bytes &&
              llc.downstream_read_bytes == 2 * ce_bytes, "fabric timing changed the transmitted bytes");
    }
}

static void global_payload_service() {
    DAG dag;
    auto* first = add(dag, "copy", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 0, Tile(0,0,4,32));
    first->data_type = DataType::BF16;
    first->op_type = OpType::CP_DRAM2SRAM_TMA;
    first->matrix_leading_dim = 64; // Four 64 B spans in four separate 128 B lines.
    first->charge_global_payload_bytes = true;
    auto* second = add(dag, "copy", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 1, first->tile);
    second->data_type = first->data_type;
    second->op_type = first->op_type;
    second->matrix_leading_dim = first->matrix_leading_dim;
    second->charge_global_payload_bytes = true;
    L2Cache cache(2048,128,1,64,64,16,false,2048,1,1000,1000,0,true);
    TMAUnit engine(0,1,64);
    check(engine.enqueue(first,0,&cache) == 4 && engine.enqueue(second,0,&cache) == 4, "wrong AIU request geometry");
    std::vector<int> completion_cycles;
    for (int cycle = 0; cycle < 8; ++cycle) {
        auto issued = engine.step(cycle);
        cache.step(cycle);
        check(cache.request_bytes == 64u * (cycle + 1), "concurrent AIU commands exceeded source service rate");
        if (!issued.empty()) completion_cycles.push_back(cycle);
    }
    check(first->global_request_bytes == 256 && second->global_request_bytes == 256 &&
          completion_cycles == std::vector<int>{3,7}, "wrong effective AIU payload or completion time");
    check(cache.downstream_read_bytes == 256, "AIU did not fill or reuse the requested ranges");

    auto* load = add(dag, "read", TransferWork{OpType::LD_DRAM2REG}, 0, Tile(0,0,1,4));
    load->data_type = DataType::BF16;
    load->charge_global_payload_bytes = true;
    load->lane_offsets = {63,63};
    auto requests = cache.get_dram_requests(*load, 0);
    check(requests.size() == 2 && requests[0].key.line_addr == 0 && requests[0].bytes == 2 &&
          requests[1].key.line_addr == 128 && requests[1].bytes == 2, "overlapping lanes or line crossing miscounted");
}

static void global_payload_replay() {
    auto cfg = profile();
    cfg.workload_type = WorkloadType::PPU_DEVICE_IR;
    cfg.architecture.charge_global_payload_bytes = true;
    DAG dag;
    auto* load = add(dag,"ld.dram2reg",TransferWork{OpType::LD_DRAM2REG},0);
    auto* copy = add(dag,"cp.dram2sram_tma",TransferWork{OpType::CP_DRAM2SRAM_TMA},0);
    copy->depends_on = {load->id};

    for (int run_index = 0; run_index < 2; ++run_index) {
        Simulator sim(&dag,cfg);
        check(load->global_request_bytes == 0 && copy->global_request_bytes == 0,
              "source traffic leaked into a new simulation");
        while (!load->global_request_bytes && sim.cycle < 100) sim.step();
        check(load->global_request_bytes == 16 && !load->finished, "load should be in flight");
        std::ostringstream report;
        sim.output_stream = &report;
        sim.print_results();
        check(report.str().find("Global source request bytes by operation/tensor: ld.dram2reg,0,16\n") !=
              std::string::npos, "in-flight source traffic was omitted from the report");

        run(sim);
        check(load->global_request_bytes == 16 && copy->global_request_bytes == 16 &&
              sim.simulated_gpu->l2->request_bytes == 32, "source report differs from cache ingress");
    }
}

static void partial_writeback() {
    L2Cache llc(128,128,1,64,64,32,false,64,10,1000,1000,0,true);
    L2Cache ce(512,128,1,64,64,32,false,64,10,1000,1000,0,true);
    ce.downstream = &llc;
    ce.write_miss = WriteMissPolicy::WriteThrough;
    llc.write_miss = WriteMissPolicy::AllocateWrittenBytes;
    int cycle = 0;
    auto step = [&]() {
        auto done = llc.step(cycle);
        llc.deliver_fills(done, cycle);
        auto local = ce.step(cycle++);
        done.insert(done.end(), local.begin(), local.end());
        return done;
    };
    auto await = [&](int id) {
        const int limit = cycle + 100;
        while (cycle < limit) {
            auto done = step();
            if (std::find(done.begin(), done.end(), id) != done.end()) return;
        }
        check(false, "cache transaction did not complete");
    };

    // Complementary writes from two requests cover one full cache line.
    ce.enqueue_transaction_key(0,{0,0},true,64,false,{{0,32},{64,96}});
    ce.enqueue_transaction_key(1,{0,32},true,64,false,{{0,32},{64,96}});
    await(1);
    check(ce.completed_downstream_write_bytes == 128 && llc.downstream_bytes == 0,
          "full coverage from split writes fetched old data or waited for HBM");
    ce.enqueue_transaction_key(2,{0,0},false);
    await(2);
    check(llc.downstream_read_bytes == 0, "read of fully covered line missed LLC");

    ce.enqueue_transaction_key(3,{0,128},true,32,false,{{16,32},{48,64}});
    await(3);
    check(llc.downstream_writeback_bytes == 128 && llc.completed_downstream_writeback_bytes == 0,
          "eviction did not separate store acknowledgement from HBM completion");
    llc.enqueue_transaction_key(4,{0,144},false,16);
    await(4);
    check(llc.downstream_read_bytes == 0, "written bytes on a partial line missed");
    llc.enqueue_transaction_key(5,{0,160},false,16);
    await(5);
    check(llc.downstream_read_bytes == 16 && llc.downstream_write_allocate_read_bytes == 0 &&
          llc.completed_downstream_writeback_bytes == 128 && llc.last_downstream_writeback_cycle >= 0,
          "unwritten bytes did not demand a fill or dirty writeback was lost");

    ce.enqueue_transaction_key(6,{0,256},true,32,false,{{0,16},{64,80}});
    await(6);
    ce.enqueue_transaction_key(7,{0,384},true,32);
    await(7);
    check(llc.downstream_writeback_bytes == 192, "partial eviction wrote unwritten bytes");
    int store_done = cycle - 1;
    while (cycle < store_done + 32) step();
    check(llc.completed_downstream_writeback_bytes == 192 &&
          llc.last_downstream_writeback_cycle > store_done, "dirty data did not retire after the store");

    // A cached read covers 16 B. A 32 B store overlaps only its last 8 B.
    ce.enqueue_transaction_key(8,{0,512},false,16);
    await(8);
    auto ce_hits = ce.hit_bytes;
    auto llc_hits = llc.hit_bytes;
    ce.enqueue_transaction_key(9,{0,520},true,32);
    await(9);
    check(ce.hit_bytes - ce_hits == 8 && llc.hit_bytes - llc_hits == 8,
          "partial store reported bytes outside the valid range as hits");
    auto hbm_reads = llc.downstream_read_bytes;
    auto ce_reads = ce.downstream_read_bytes;
    ce.enqueue_transaction_key(10,{0,520},false,32);
    await(10);
    check(ce.downstream_read_bytes - ce_reads == 24 && llc.downstream_read_bytes == hbm_reads,
          "write-through allocated at CE or failed to allocate at LLC");
}

static void effective_cache_ranges() {
    L2Cache cache(256,128,1,64,64,16,false,8,4,1000,1000,0,true);
    cache.enqueue_transaction_key(0,{0,0},false,16);
    cache.enqueue_transaction_key(1,{0,0},false,16);
    cache.enqueue_transaction_key(2,{0,8},false,16);
    cache.enqueue_transaction_key(3,{0,32},false,8);
    cache.enqueue_transaction_key(4,{0,0},false,12,false,{{4,12},{36,40}});

    std::vector<int> completed(7, -1);
    auto advance = [&](int first, int last) {
        for (int cycle = first; cycle < last; ++cycle) {
            for (int id : cache.step(cycle)) {
                check(completed.at(id) < 0, "cache completed a request twice");
                completed[id] = cycle;
            }
        }
    };
    advance(0, 20);
    check(completed[0] >= 0 && completed[0] == completed[1] &&
          completed[2] == completed[0] + 1 && completed[3] == completed[2] + 1 &&
          completed[4] == completed[3], "a waiter finished at the wrong range's return time");
    check(cache.downstream_read_bytes == 32 && cache.read_merged_misses == 3,
          "overlapping and disjoint ranges generated incorrect traffic");

    cache.enqueue_transaction_key(5,{0,8},false,32);
    advance(20, 40);
    check(completed[5] >= 20 && cache.downstream_read_bytes == 40 && cache.read_hit_bytes == 24 &&
          cache.read_hits == 0, "partial hit did not fetch only the missing bytes");
    cache.enqueue_transaction_key(6,{0,8},false,32);
    advance(40, 60);
    check(completed[6] >= 40 && cache.read_hits == 1 && cache.read_hit_bytes == 56 &&
          cache.downstream_read_bytes == 40, "completed fill did not become resident");
}

static void copy_backpressure() {
    for (int rate : {64,128}) {
        for (int mode = 0; mode < 4; ++mode) {
            DAG dag;
            auto* copy = add(dag,"copy",TransferWork{OpType::CP_DRAM2SRAM_TMA},0,Tile(0,0,1,1024));
            copy->op_type = OpType::CP_DRAM2SRAM_TMA;
            L2Cache cache(4096,128,1,2048,2048,16,false,2048,1,1000,1000);
            TMAUnit engine(0,1,rate);
            check(engine.enqueue(copy,0,&cache) == 16, "wrong number of blocked copy requests");
            std::vector<int> arrivals;
            int done = -1;
            for (int cycle = 0; cycle < 128 && done < 0; ++cycle) {
                cache.step(cycle);
                bool blocked = (mode == 1 && cycle < 32) || (mode == 2 && cycle >= 8 && cycle < 24) ||
                               (mode == 3 && (cycle % 5 < 2));
                if (blocked)
                    for (int i = 0; i < 16; ++i)
                        check(cache.enqueue_transaction_key(i+1,{1,0},false), "test failed to fill cache queue");
                auto before = copy->global_request_bytes;
                auto complete = engine.step(cycle);
                auto accepted = copy->global_request_bytes - before;
                check(accepted == 0 || (!blocked && accepted == 128), "copy banked excess bandwidth while blocked");
                if (accepted) {
                    if (!arrivals.empty())
                        check(cycle - arrivals.back() >= 128 / rate, "copy violated configured byte rate");
                    arrivals.push_back(cycle);
                }
                if (!complete.empty()) {
                    check(complete == std::vector<int>{copy->id}, "copy acknowledged the wrong command");
                    done = cycle;
                }
            }
            check(arrivals.size() == 16 && done == arrivals.back() && copy->global_request_bytes == 2048,
                  "copy retry lost or duplicated a request");
            if (mode == 0) check(done == 2048 / rate - 1, "unblocked copy lost bandwidth");
            if (mode == 1) check(arrivals.front() == 32 && done == 32 + 15 * (128/rate),
                                 "recovered copy did not sustain its configured service rate");
            if (mode == 2)
                check(std::find(arrivals.begin(), arrivals.end(), 24) != arrivals.end(),
                      "mid-command copy lost partial request progress");
        }
    }
}

static void kvd_cache_hierarchy() {
    auto cfg = profile();
    cfg.num_sms = 4;
    cfg.architecture.local_cache = {2,1024,256,128,11,16};
    cfg.architecture.kvd_cache = {1,256,128,128,3,16};
    cfg.architecture.local_write_miss = WriteMissPolicy::WriteThrough;
    cfg.architecture.device_write_miss = WriteMissPolicy::AllocateWrittenBytes;
    cfg.architecture.charge_global_payload_bytes = true;
    auto read = [](DAG& dag, int block, int cu, int offset, DAGNode* predecessor = nullptr) {
        auto* load = add(dag, "ld.dram2reg", TransferWork{OpType::LD_DRAM2REG}, 0, Tile(0,offset,1,8), block);
        load->sm_id = cu;
        if (predecessor) load->depends_on = {predecessor->id};
        return load;
    };
    {
        DAG dag;
        auto* cold = read(dag,0,0,0);
        auto* kvd_hit = read(dag,0,0,0,cold);
        auto* ce_hit = read(dag,1,1,0,kvd_hit);
        auto* llc_hit = read(dag,2,2,0,ce_hit);
        auto* consumer = add(dag,"vec",VectorWork{8},0,Tile(0,0,1,8),2);
        consumer->depends_on = {llc_hit->id};
        Simulator sim(&dag,cfg);
        run(sim);
        auto duration = [](auto* node) { return node->end - node->issue_cycle; };
        check(duration(cold) > duration(llc_hit) && duration(llc_hit) > duration(ce_hit) &&
              duration(ce_hit) > duration(kvd_hit), "incorrect per-level read completion timing");
        check(consumer->issue_cycle > llc_hit->end, "consumer became ready before the fill returned");
        auto* gpu = sim.simulated_gpu;
        check(gpu->kvd_caches[0]->read_hits == 1 && gpu->kvd_caches[1]->read_hits == 0 &&
              gpu->kvd_caches[2]->read_hits == 0 &&
              gpu->local_caches[0]->read_hits == 1 && gpu->local_caches[1]->read_hits == 0 &&
              gpu->l2->read_hits == 1 && gpu->l2->downstream_read_bytes == 16,
              "incorrect cache sharing or cold-miss traffic");
        check(gpu->kvd_caches[0]->read_lookup_bytes == 32 && gpu->kvd_caches[0]->read_hit_bytes == 16 &&
              gpu->local_caches[0]->read_lookup_bytes == 32, "lower cache looked up bytes outside the payload");
    }
    {
        // A, B, A, C refreshes A and evicts B. Two blocks share this KVD.
        DAG dag;
        DAGNode* previous = nullptr;
        for (int offset : {0,64,0,128,0,64})
            previous = read(dag,dag.nodes.size() % 2,0,offset,previous);
        Simulator sim(&dag,cfg);
        run(sim);
        auto* gpu = sim.simulated_gpu;
        check(gpu->kvd_caches[0]->read_hits == 2 && gpu->kvd_caches[0]->downstream_read_bytes == 64 &&
              gpu->local_caches[0]->read_hits == 1 && gpu->l2->downstream_read_bytes == 48,
              "LRU refresh, re-read after eviction, or same-CU sharing failed");
    }
    {
        // The configured group shares a fill across distinct CUs.
        DAG dag;
        cfg.architecture.kvd_cache.cus_per_cache = 2;
        auto* first = read(dag,0,0,0);
        auto* second = read(dag,1,1,0);
        auto* store = add(dag, "st.reg2dram", TransferWork{OpType::ST_REG2DRAM}, 0, Tile(0,0,1,8), 1);
        store->depends_on = {first->id, second->id};
        auto* reread = read(dag,0,0,0,store);
        Simulator sim(&dag,cfg);
        run(sim);
        auto* gpu = sim.simulated_gpu;
        check(gpu->kvd_caches.size() == 2 && gpu->cache_by_cu[0] == gpu->cache_by_cu[1] &&
              gpu->cache_by_cu[0] != gpu->cache_by_cu[2], "wrong configured KVD grouping");
        check(first->end == second->end && gpu->kvd_caches[0]->read_merged_misses == 1 &&
              gpu->kvd_caches[0]->read_hits == 1 && reread->issue_cycle > store->end,
              "pending fill merge or write-after-read completion failed");
        check(gpu->kvd_caches[0]->completed_downstream_write_bytes == 16 &&
              gpu->local_caches[0]->completed_downstream_write_bytes == 16 &&
              gpu->l2->downstream_write_allocate_read_bytes == 0 && gpu->l2->downstream_read_bytes == 16,
              "warm KVD store did not write through without a read fill");
    }
}

static void work_validation() {
    auto cfg = profile();
    DAG matrix, reduction, endpoint, range;
    add(matrix, "mma", VectorWork{8}, 0);
    add(reduction, "vec", VectorWork{8,1,999}, 0);
    add(endpoint, "ld.dram2reg", TransferWork{OpType::ST_REG2DRAM}, 0);
    add(range, "ld.dram2reg", TransferWork{OpType::LD_DRAM2REG}, 0, Tile(-1,0,1,8));
    rejected(matrix,cfg,"node 0 (trace-0, mma): matrix instruction requires MatrixWork");
    rejected(reduction,cfg,"reduction_length");
    rejected(endpoint,cfg,"endpoints");
    rejected(range,cfg,"offset");
    DAG cycle;
    auto* a = add(cycle,"vec",VectorWork{8},0);
    auto* b = add(cycle,"vec",VectorWork{8},1);
    a->issue_depends_on = {b->id};
    cycle.add_event_dependency(a->id,NodeEvent::OperandsRead,b->id);
    rejected(cycle,cfg,"dependency cycle");
    timing(); // legal 9-element reduction in two batches
}

static void cooperative_timing() {
    auto cfg = profile();
    auto& op = cfg.architecture.instructions.at("matrix");
    op.participants = 2;
    for (int ii : {0,2,7}) {
        op.issue_interval = ii;
        DAG dag;
        for (int g=0; g<2; ++g)
            for (int w=0; w<2; ++w)
                add(dag,"matrix",MatrixWork{8,8,16,DataType::FP16,DataType::FP32},w)->collective_id = g;
        if (ii == 0) {
            rejected(dag,cfg,"missing cooperative timing");
            continue;
        }
        Simulator sim(&dag,cfg);
        run(sim);
        check(dag.nodes[2]->start - dag.nodes[0]->start == ii &&
              dag.nodes[2]->end == dag.nodes[0]->start + ii + op.result_latency, "cooperative II/L");
        std::cout << "II=" << ii << " first/second/result=" << dag.nodes[0]->start << '/'
                  << dag.nodes[2]->start << '/' << dag.nodes[2]->end << '\n';
    }
}

static void slot_reuse() {
    auto cfg = profile();
    cfg.architecture.capacity.warps = 1;
    DAG dag;
    for (int tb=0; tb<100; ++tb) {
        auto* n = add(dag,"vec",VectorWork{8},0,Tile(0,0,1,8),tb);
        if (tb) n->depends_on = {tb-1};
    }
    Simulator sim(&dag,cfg);
    auto* sched = sim.node_id_to_sp.front()->sp_scheduler;
    run(sim);
    check(sched->scheduler_warp_num == 1 && sched->warp_slots.empty() &&
          sched->resident_warps.empty() && sched->free_slots.size() == 1, "unbounded slot state");
    for (auto* n : dag.nodes) {
        check(n->scheduler_slot == -1 && n->finished, "node kept retired slot");
        if (n->id) check(n->start > dag.nodes[n->id-1]->end, "lost off-resident wakeup");
    }
    std::cout << "100 blocks; slot high water=" << sched->scheduler_warp_num
              << " retired=" << sim.completed_node_count << '\n';
}

static int destination_run(CopyDestination mode, int bandwidth, bool compete, bool shared = false) {
    auto cfg = profile();
    cfg.sram_bandwidth_bytes_per_cycle = bandwidth;
    cfg.architecture.async_load_destination = mode;
    cfg.architecture.dedicated_write_bytes_per_cycle = bandwidth;
    cfg.architecture.shared_duplex_budget = shared;
    DAG dag;
    auto* copy = add(dag,"cp.dram2sram_tma",TransferWork{OpType::CP_DRAM2SRAM_TMA},0,Tile(0,0,1,2048));
    if (compete) {
        auto* store = add(dag,shared ? "ld.sram2reg" : "st.reg2sram",
            TransferWork{shared ? OpType::LD_SRAM2REG : OpType::ST_REG2SRAM},1,Tile(0,0,1,2048));
        dag.add_event_dependency(copy->id,NodeEvent::TransactionsIssued,store->id);
    }
    auto* consume = add(dag,"vec",VectorWork{8},0);
    consume->depends_on = {copy->id};
    Simulator sim(&dag,cfg);
    run(sim);
    check(copy->start < copy->tma_issue_complete_cycle && copy->tma_issue_complete_cycle < copy->end &&
          consume->start == copy->end + 1, "async copy milestones");
    std::cout << "destination=" << int(mode) << " B/cycle=" << bandwidth << " competitor=" << compete
              << " accepted/issued/visible/consumer=" << copy->start << '/' << copy->tma_issue_complete_cycle
              << '/' << copy->end << '/' << consume->start << '\n';
    return copy->end;
}

static void destination_port() {
    int fast = destination_run(CopyDestination::SharedWritePort,128,false);
    int slow = destination_run(CopyDestination::SharedWritePort,1,false);
    check(slow > fast && destination_run(CopyDestination::SharedWritePort,1,true) > slow, "shared TSM port");
    int dedicated = destination_run(CopyDestination::DedicatedWritePort,1,false);
    check(dedicated == slow && destination_run(CopyDestination::DedicatedWritePort,1,true) == dedicated,
          "dedicated port interference");
    check(destination_run(CopyDestination::EndToEnd,1,false) < fast, "destination counted twice");
    int shared = destination_run(CopyDestination::SharedWritePort,1,false,true);
    check(destination_run(CopyDestination::SharedWritePort,1,true,true) > shared,
          "AIU destination write escaped ordinary TSM read budget");
    int separate = destination_run(CopyDestination::DedicatedWritePort,1,false,true);
    check(destination_run(CopyDestination::DedicatedWritePort,1,true,true) == separate,
          "dedicated AIU port incorrectly shares ordinary TSM reads");
}

// Check the graph itself: total FLOPs cannot detect a stale slot or a wrong accumulator.
static void ppu_gemm_dependencies() {
    auto dag = build_gemm_ppu15(64, 64, 96, 16384);
    std::array<std::array<std::set<int>, 2>, 3> readers;
    std::map<std::pair<int, int>, int> accumulator;
    std::array<int, 2> copies{};
    int cast_count = 0;
    for (auto* node : dag->nodes) {
        const auto& deps = node->depends_on;
        if (node->op == "ppu15.aiu_load") {
            int tensor = node->matrix_id;
            int stage = copies.at(tensor)++;
            const std::set<int> expected = stage < 2 ? std::set<int>{} : readers.at(stage-2)[tensor];
            check(std::set<int>(deps.begin(), deps.end()) == expected, "AIU overwrote a live TSM slot");
        } else if (node->op == "ppu15.tsm_fragment_load") {
            check(deps.size() == 1, "TSM fragment needs its AIU producer");
            auto* copy = dag->nodes.at(deps[0]);
            check(copy->op == "ppu15.aiu_load", "TSM fragment producer");
            int tensor = copy->matrix_id;
            int stage = (tensor == 0 ? copy->tile.c_off : copy->tile.r_off) / 32;
            check(node->matrix_id == 3 + 2 * (stage % 2) + tensor, "TSM source slot");
            readers.at(stage).at(tensor).insert(node->id);
        } else if (node->op == ppu15::Bf16Mma::mnemonic) {
            auto key = std::make_pair(node->tile.r_off, node->tile.c_off);
            auto previous = accumulator.find(key);
            check(deps.size() == (previous == accumulator.end() ? 2u : 3u), "MMA dependency count");
            auto* a = dag->nodes.at(deps[0]);
            auto* b = dag->nodes.at(deps[1]);
            check(a->op == "ppu15.tsm_fragment_load" && b->op == a->op &&
                  a->matrix_id % 2 == 1 && b->matrix_id == a->matrix_id + 1 &&
                  a->warp_id == node->warp_id && b->warp_id == node->warp_id &&
                  a->tile.r_off == key.first && b->tile.c_off == key.second &&
                  a->tile.c_off == b->tile.r_off, "MMA operand fragment mismatch");
            if (previous != accumulator.end()) {
                check(deps[2] == previous->second, "broken FP32 accumulator chain");
                for (auto* read : {a, b}) {
                    const auto& edges = dag->nodes.at(previous->second)->event_edges;
                    check(std::any_of(edges.begin(), edges.end(), [&](const EventEdge& e) {
                        return e.target == read->id && e.event == NodeEvent::OperandsRead;
                    }), "register fragment reused before MMA operand capture");
                }
            }
            accumulator[key] = node->id;
        } else if (node->op == "ppu15.cast_bf16") {
            std::set<int> final;
            for (int col = 0; col < 64; col += 16)
                final.insert(accumulator.at({node->tile.r_off, col}));
            check(std::set<int>(deps.begin(), deps.end()) == final, "cast before final accumulation");
            ++cast_count;
        }
    }
    check(copies[0] == 3 && copies[1] == 3 && cast_count == 4, "incomplete PPU mainloop");
    for (auto& stage : readers)
        check(stage[0].size() == 8 && stage[1].size() == 32, "TSM fragment reuse");
}

static void dram_service() {
    for (int idle : {0, 16}) {
        for (bool mixed : {false, true}) {
            DRAMModel dram(128, 0, 128, 1000, 1000);
            for (int c = 0; c < idle; ++c) dram.step(c);
            for (unsigned i = 0; i < 16; ++i)
                dram.enqueue({{0, i}, 128, mixed && i % 2 == 1, {}}, idle);
            int bytes = 0, writes = 0;
            for (int c = 0; c < 16; ++c) {
                auto done = dram.step(idle + c);
                check(done.size() == 1, "idle credit changed DRAM burst");
                bytes += done.front().bytes;
                writes += done.front().write;
            }
            check(bytes == 2048 && writes == (mixed ? 8 : 0), "DRAM burst accounting");
            std::cout << "idle=" << idle << " first=128 B, 16 service cycles, bytes="
                      << bytes << ", writes=" << writes << '\n';
        }
    }
    // 97 B per memory tick, memory running at half the core clock = 48.5 B/core cycle.
    DRAMModel narrow(97, 16, 128, 1000, 500);
    for (unsigned i = 0; i < 97; ++i) narrow.enqueue({{0,i},128,false,{}}, 0);
    int bytes = 0;
    for (int c = 0; c < 16 + 256; ++c) {
        bytes += static_cast<int>(narrow.step(c).size()) * 128;
        int service_cycles = std::max(0, c - 16 + 1);
        check(bytes == (service_cycles * 97 / (2 * 128)) * 128, "fractional/latency DRAM credit");
    }
    std::cout << "48.5 B/core cycle: " << bytes << " bytes in 256 service cycles\n";
}

static void fu_arbitration() {
    for (const std::string kind : {"Tensor", "VectorALU", "CopyCommand"}) {
        for (int count : {1, 2}) {
            auto cfg = profile();
            cfg.architecture.schedulers_per_cu = 1;
            cfg.architecture.fu_instances[kind] = count;
            cfg.architecture.instructions.at("vec").issue_interval = 4;
            cfg.silence_mode = false;
            DAG dag;
            for (int i = 0; i < 4; ++i) {
                if (kind == "Tensor") add(dag, "matrix", MatrixWork{8,8,16,DataType::FP16,DataType::FP32}, 0);
                if (kind == "VectorALU") add(dag, "vec", VectorWork{8}, 0);
                if (kind == "CopyCommand")
                    add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 0,
                        Tile(0, i*64, 1, 64));
            }
            Simulator sim(&dag,cfg);
            std::ostringstream trace;
            sim.output_stream = &trace;
            check(sim.run(20000, false), "FU arbitration timed out");
            std::cout << kind << " instances=" << count << " cycle/FU:";
            for (int i = 0; i < 4; ++i) {
                auto* node = dag.nodes[i];
                int gap = (i / count) * 4 + i % count;
                check(node->start == dag.nodes[0]->start + gap && node->first_fu_instance == i % count,
                      "wrong FU interval or scheduler dispatch width");
                std::string expected = "node=" + std::to_string(i) + " CU=0 warp=0 scheduler=0 FU="
                    + kind + "[" + std::to_string(i % count) + "]";
                check(trace.str().find(expected) != std::string::npos, "missing actual FU in trace");
                if (kind == "CopyCommand" && i > 0)
                    check(node->tma_issue_complete_cycle - dag.nodes[i-1]->tma_issue_complete_cycle == 8,
                          "more command entries multiplied copy payload bandwidth");
                std::cout << ' ' << node->start << '/' << node->first_fu_instance;
            }
            std::cout << '\n';
        }
    }
}

static void fu_batch_and_collective_trace() {
    auto cfg = profile();
    cfg.architecture.fu_instances["Tensor"] = 2;
    cfg.architecture.fu_instances["VectorALU"] = 2;
    cfg.architecture.instructions.at("matrix").participants = 2;
    cfg.silence_mode = false;
    DAG dag;
    for (int group = 0; group < 2; ++group) {
        for (int warp = 0; warp < 2; ++warp)
            add(dag,"matrix",MatrixWork{8,8,16,DataType::FP16,DataType::FP32},warp)->collective_id = group;
    }
    auto* vec = add(dag,"vec",VectorWork{16},1,Tile(0,0,1,16));
    vec->depends_on = {3};
    Simulator sim(&dag,cfg);
    std::ostringstream trace;
    sim.output_stream = &trace;
    check(sim.run(20000,false), "shared FU collective timed out");
    for (int group = 0; group < 2; ++group) {
        for (int warp = 0; warp < 2; ++warp) {
            auto* fragment = dag.nodes[2*group + warp];
            check(fragment->start == dag.nodes[0]->start + group && fragment->first_fu_instance == group,
                  "collective consumed multiple issue slots or FU reservations");
        }
    }
    check(vec->batch_fu_instances == std::vector<int>({0,1}) &&
          trace.str().find("FU_by_batch=0,1") != std::string::npos, "wrong multi-batch FU trace");
}

static int store_milestones(OpType path, int queue_depth) {
    auto cfg = profile();
    cfg.silence_mode = false;
    cfg.l2_queue_depth = queue_depth;
    cfg.l2_write_bandwidth_bytes_per_cycle = 16;
    cfg.tma_issue_rate_bytes_per_cycle = 256;
    const auto op = path == OpType::ST_REG2DRAM ? "st.reg2dram" : "cp.sram2dram_tma";
    DAG dag;
    auto* node = add(dag,op,TransferWork{path},0,Tile(0,0,1,1024));
    Simulator sim(&dag,cfg);
    std::ostringstream trace;
    sim.output_stream = &trace;
    check(sim.run(20000, false), "output store timed out");
    int issued = node->event_cycles[static_cast<int>(NodeEvent::TransactionsIssued)];
    int accepted = node->event_cycles[static_cast<int>(NodeEvent::CommandAccepted)];
    check(accepted == node->issue_cycle && accepted < issued && issued < node->end && node->end == sim.cycle,
          "output milestones out of order");
    auto field = [&](const std::string& label, int value) {
        check(trace.str().find(label + std::to_string(value) + "\n") != std::string::npos, label);
    };
    field("Last logical output store start cycle: ", accepted);
    field("Last output write transaction accepted by cache cycle: ", issued);
    field("Kernel completion cycle (all nodes retired): ", node->end);
    auto events = "command/issued/read/result= " + std::to_string(accepted) + " " + std::to_string(issued) + " ";
    check(trace.str().find(events) != std::string::npos, "missing store event trace");
    std::cout << op << " queue=" << queue_depth << " start/issued/retired="
              << accepted << '/' << issued << '/' << node->end << '\n';
    return issued - accepted;
}

static void output_write_timing() {
    for (auto path : {OpType::ST_REG2DRAM, OpType::CP_SRAM2DRAM_TMA}) {
        int open = store_milestones(path, 64);
        check(store_milestones(path, 1) > open, "backpressure did not delay output transactions");
    }
}

static void issue_release_timing() {
    for (bool async : {false, true}) {
        auto cfg = profile();
        auto& vec = cfg.architecture.instructions.at("vec");
        vec.issue_interval = 1;
        vec.result_latency = 7;
        cfg.architecture.instructions.at("matrix").issue_interval = 1;
        for (char event : {'A', 'I', 'D'}) {
            DAG dag;
            auto* pred = async
                ? add(dag, "cp.dram2sram_tma", TransferWork{OpType::CP_DRAM2SRAM_TMA}, 0, Tile(0,0,1,256))
                : add(dag, "vec", VectorWork{32}, 0, Tile(0,0,1,32));
            auto* succ = add(dag, "matrix", MatrixWork{8,8,16,DataType::FP16,DataType::FP32}, 1);
            if (event == 'A') dag.add_event_dependency(pred->id, NodeEvent::CommandAccepted, succ->id);
            if (event == 'I') succ->issue_depends_on.push_back(pred->id);
            if (event == 'D') succ->depends_on.push_back(pred->id);
            Simulator sim(&dag, cfg);
            run(sim);
            int first = pred->issue_cycle;
            int issued = pred->event_cycles[static_cast<int>(NodeEvent::TransactionsIssued)];
            check(pred->issue_release_cycle == first + (async ? 0 : 3), "wrong I release point");
            if (async) check(issued > first && pred->end > issued, "async payload finished at enqueue");
            else check(pred->total_transactions == 4 && pred->end == first + 10, "wrong four-batch timing");
            int release = event == 'A' ? first : event == 'I' ? pred->issue_release_cycle : pred->end;
            check(succ->issue_cycle == release + 1, "wrong successor wakeup cycle");
        }
    }
}

static void tsm_bank_words() {
    Memory port(0,128,1);
    check(port.enqueue(0,256,0,2) && !port.enqueue(1,256,1,2), "expected read queue backpressure");
    check(port.step(3).empty() && port.step(4) == std::vector<int>{0}, "wrong accepted read duration");
    check(port.enqueue(1,256,4,2) && port.num_loads_with_conflicts == 2 &&
          port.total_bank_conflict_cycles == 4, "rejected retry inflated conflict stats");
    // Two 128-byte-separated addresses alias bank 0. Two halfwords of one word broadcast.
    for (auto dtype : {DataType::BF16, DataType::FP32}) {
        DAG dag;
        auto* n = add(dag, "read", TransferWork{OpType::LD_SRAM2REG}, 0, Tile(0,0,1,2));
        n->data_type = dtype;
        n->count_distinct_bank_words = true;
        int size = n->element_size_bytes();
        for (auto [second, penalty] : std::vector<std::pair<int,int>>{{0,0},{1,0},{128/size,1}}) {
            n->lane_offsets = {0,second};
            std::vector<int> bytes, conflicts;
            compute_sram_subops(*n, size, &bytes, &conflicts, 128);
            check(bytes == std::vector<int>{2 * size} && conflicts == std::vector<int>{penalty},
                  "incorrect bank-word service");
        }
    }
    // Verify every native address in all four requests with a lane-major sentinel table.
    DAG dag;
    auto* n = add(dag, "read", TransferWork{OpType::LD_SRAM2REG}, 0, Tile(0,0,1,256));
    n->data_type = DataType::BF16;
    n->count_distinct_bank_words = true;
    n->tsm_elements_per_lane = 8;
    for (int lane = 0; lane < 32; ++lane)
        for (int slot = 0; slot < 8; ++slot) n->fragment_offsets.push_back(8 * lane + slot);
    std::vector<int> bytes, conflicts;
    compute_sram_subops(*n, 4, &bytes, &conflicts, 128);
    check(bytes == std::vector<int>(4,128) && conflicts == std::vector<int>(4,3), "wrong x4 bank service");
    // Compare both source representations at every lane/slot for both service widths.
    auto* vec = add(dag, "read", TransferWork{OpType::LD_SRAM2REG}, 0, Tile(0,0,1,256));
    vec->data_type = DataType::BF16;
    vec->tsm_elements_per_lane = 8;
    for (int lane = 0; lane < 32; ++lane) vec->lane_offsets.push_back(8 * lane);
    for (int chunk : {3,4,8}) {
        for (int first = 0; first < 16; first += chunk) {
            int count = std::min(chunk,16-first);
            std::vector<std::uint64_t> expected;
            for (int lane = 0; lane < 32; ++lane)
                for (int b = first; b < first+count; ++b) expected.push_back(16*lane+b);
            for (auto* read : {vec,n}) {
                std::vector<std::uint64_t> addresses;
                visit_tsm_read_beat(*read, first, count, [&](std::uint64_t addr, int size) {
                    for (int b = 0; b < size; ++b) addresses.push_back(addr+b);
                });
                check(addresses == expected, "vector/fragment service address mismatch");
            }
        }
    }
}

static void bounded_cache_flow() {
    {
        L2Cache cache(128,128,1,128,128,32,false,8,30,1000,1000,0,true);
        cache.write_miss = WriteMissPolicy::AllocateWrittenBytes;
        cache.writeback_limit_bytes = 128;
        for (int id=0;id<20;++id) cache.enqueue_transaction_key(id,{0,128ULL*id},true,id%2 ? 16 : 128);
        int last_completion = -1, count = 0;
        for (int cycle=0;cycle<2000;++cycle) {
            auto done = cache.step(cycle);
            int bytes = 0;
            for (int id : done) bytes += id%2 ? 16 : 128;
            if (!done.empty()) {
                if (cycle-last_completion > 5) check(bytes <= 128,"writeback stall banked a bandwidth burst");
                last_completion = cycle;
                count += done.size();
            }
        }
        check(count == 20,"writeback recovery did not complete all stores");
    }
    {
        L2Cache llc(128,128,1,64,64,1,false,4,20,1000,1000,0,true);
        L2Cache ce(128,128,1,64,64,1,false,4,20,1000,1000,8,true);
        ce.downstream = &llc;
        ce.write_miss = WriteMissPolicy::WriteThrough;
        llc.write_miss = WriteMissPolicy::AllocateWrittenBytes;
        ce.inflight_limit = 2;
        llc.inflight_limit = 1;
        llc.writeback_limit_bytes = 7;
        int accepted = 0;
        std::set<int> done;
        for (int cycle=0;cycle<10000;++cycle) {
            if (accepted < 20 && ce.enqueue_transaction_key(accepted,{0,128ULL*(accepted/2)},accepted%2==0,32))
                ++accepted;
            auto lower = llc.step(cycle);
            llc.deliver_fills(lower,cycle);
            for (int id : ce.step(cycle)) check(done.insert(id).second,"duplicate hierarchical completion");
            check(ce.outstanding_requests <= 2 && llc.outstanding_requests <= 1 && llc.writeback_bytes <= 7,
                  "hierarchical backpressure exceeded limits");
        }
        check(done.size() == 20 && llc.writeback_bytes == 0 && ce.completed_downstream_write_bytes == 320,
              "mixed hierarchical traffic failed to drain");
    }
    for (bool writes : {false,true}) {
        L2Cache cache(128,128,1,128,128,1,false,1,500,1000,1000,0,true);
        cache.inflight_limit = 2;
        cache.writeback_limit_bytes = 16;
        cache.write_miss = WriteMissPolicy::AllocateWrittenBytes;
        int accepted = 0;
        std::set<int> done;
        for (int cycle = 0; cycle < 40000 && done.size() < 6; ++cycle) {
            if (accepted < 6 && cache.enqueue_transaction_key(accepted,{0,128ULL*accepted},writes,writes ? 128 : 16))
                ++accepted;
            for (int id : cache.step(cycle)) check(done.insert(id).second,"duplicate bounded completion");
            check(cache.outstanding_requests <= 2 && cache.writeback_bytes <= 16,"flow budget exceeded");
            if (cycle == 99) check(accepted <= (writes ? 3 : 2),"slow memory failed to backpressure ingress");
        }
        check(done.size() == 6 && cache.outstanding_requests == 0,"bounded traffic deadlocked");
        if (writes)
            check(cache.downstream_writeback_bytes == 640 && cache.completed_downstream_writeback_bytes == 640 &&
                  cache.writeback_blocked_cycles > 0,"segmented eviction lost dirty bytes");
        else check(cache.downstream_read_bytes == 96 && cache.inflight_full_cycles > 0,"bounded read accounting");
    }
    // Read fills also need eviction space, and writebacks share the DRAM budget.
    for (int limit : {1,16,128}) {
        L2Cache cache(128,128,1,128,128,2,false,8,8,1000,1000,0,true);
        cache.inflight_limit = 2;
        cache.writeback_limit_bytes = limit;
        cache.write_miss = WriteMissPolicy::AllocateWrittenBytes;
        cache.enqueue_transaction_key(0,{0,0},true,32);
        int cycle = 0;
        std::set<int> done;
        for (; cycle < 5; ++cycle) for (int id : cache.step(cycle)) done.insert(id);
        cache.enqueue_transaction_key(1,{0,128},false,16);
        cache.enqueue_transaction_key(2,{0,256},false,16);
        for (; cycle < 2000; ++cycle) for (int id : cache.step(cycle))
            check(done.insert(id).second,"read-fill completion duplicated");
        check(done.size() == 3 && cache.writeback_bytes == 0 && cache.downstream_read_bytes == 32 &&
              cache.completed_downstream_writeback_bytes == 32,"read fill eviction stalled or lost data");
    }
}

static void repeated_writeback_batches() {
    for (int limit : {1,7,17,32,48,60,64,96,127,128,256}) {
        for (int hierarchy : {0,1,2}) {
            for (bool read_fill : {false,true}) {
                L2Cache cache(128,128,1,128,128,16,false,128,50,1000,1000,0,true);
                L2Cache middle(128,128,1,128,128,1,false,128,50,1000,1000,0,true);
                L2Cache lower(128,128,1,128,128,1,false,128,50,1000,1000,0,true);
                cache.write_miss = WriteMissPolicy::AllocateWrittenBytes;
                cache.writeback_limit_bytes = limit;
                middle.write_miss = WriteMissPolicy::WriteThrough;
                lower.write_miss = hierarchy == 2 ? WriteMissPolicy::AllocateWrittenBytes : WriteMissPolicy::WriteThrough;
                lower.writeback_limit_bytes = limit;
                middle.inflight_limit = lower.inflight_limit = 2;
                if (hierarchy) {
                    cache.downstream = &middle;
                    middle.downstream = &lower;
                }
                std::set<int> done;
                bool trigger_sent = false;
                for (int cycle=0;cycle<15000;++cycle) {
                    if (cycle == 0) check(cache.enqueue_transaction_key(0,{0,0},true,16),"first A store rejected");
                    if (cycle == 2) check(cache.enqueue_transaction_key(1,{0,128},true,16),"B store rejected");
                    if (cycle == 4) check(cache.enqueue_transaction_key(2,{0,0},true,128),"second A store rejected");
                    // The read must follow the completed rewrite of A. Reads
                    // and writes have separate queues and can otherwise pass.
                    if (!trigger_sent && cycle >= 6 && (!read_fill || done.count(2))) {
                        trigger_sent = cache.enqueue_transaction_key(3,{0,256},!read_fill,16);
                    }
                    if (hierarchy) {
                        auto bottom = lower.step(cycle);
                        lower.deliver_fills(bottom,cycle);
                        auto forwarded = middle.step(cycle);
                        middle.deliver_fills(forwarded,cycle);
                    }
                    for (int id : cache.step(cycle)) check(done.insert(id).second,"duplicate eviction completion");
                    for (auto* owner : {&cache,&lower}) {
                        check(owner->writeback_bytes >= 0 && owner->writeback_bytes <= limit,"invalid writeback occupancy");
                        if (owner->write_miss == WriteMissPolicy::AllocateWrittenBytes)
                            check(owner->downstream_writeback_bytes - owner->completed_downstream_writeback_bytes ==
                                  static_cast<std::uint64_t>(owner->writeback_bytes),"writeback conservation failed");
                    }
                }
                check(done.size() == 4 && cache.outstanding_requests == 0 && cache.writeback_bytes == 0 &&
                      cache.downstream_writeback_bytes == 160 && cache.completed_downstream_writeback_bytes == 160,
                      "repeated address eviction failed to drain: limit=" + std::to_string(limit) +
                      " hierarchy=" + std::to_string(hierarchy) + " read=" + std::to_string(read_fill) +
                      " done=" + std::to_string(done.size()) + " sent=" + std::to_string(cache.downstream_writeback_bytes));
                check(lower.outstanding_requests == 0 && middle.outstanding_requests == 0 && lower.writeback_bytes == 0,
                      "lower cache retained outstanding work");
            }
        }
    }
}

static void shared_duplex_budget() {
    for (int latency : {8,30}) for (bool shared : {false,true}) {
        Memory port(latency,128,2);
        port.requests_per_cycle=0; port.shared_duplex_budget=shared;
        check(port.enqueue(0,4096,0) && port.enqueue(1,4096,0,0,true),"duplex enqueue");
        std::map<int,int> done;
        for (int cycle=0;cycle<=latency+64;++cycle)
            for (int id : port.step(cycle)) done[id]=cycle;
        check(done[0] == latency+32 && done[1] == latency+(shared?64:32),"duplicated TSM byte budget");
    }
    // Queue saturation must not reserve rejected work. Recovery accepts both
    // directions and every accepted byte consumes the single CU budget.
    for (int rate : {0,1,2}) {
        Memory port(30,128,1); port.shared_duplex_budget=true; port.requests_per_cycle=rate;
        int submitted=0; std::set<int> done;
        for (int cycle=0;cycle<1000;++cycle) {
            for (int id : port.step(cycle)) check(done.insert(id).second,"duplicate shared completion");
            while (submitted<16 && port.enqueue(submitted,128,cycle,0,submitted%2)) ++submitted;
        }
        check(submitted==16 && done.size()==16,"shared queue failed to recover");
    }
    auto cfg=load_device_profile(DeviceArch::PPU15);
    cfg.num_sms=1; cfg.silence_mode=true;
    DAG dag;
    for (int block=0;block<2;++block) {
        auto op=block ? OpType::ST_REG2SRAM : OpType::LD_SRAM2REG;
        auto* n=add(dag,block ? "ppu15.shared_store" : "ppu15.shared_load",TransferWork{op},0,Tile(0,0,1,32),block);
        n->data_type=DataType::FP32;
        dag.block_resources[block]={1,0,128};
    }
    Simulator sim(&dag,cfg,true); run(sim);
    check(dag.nodes[0]->start==dag.nodes[1]->start && std::abs(dag.nodes[0]->end-dag.nodes[1]->end)==1,
          "blocks did not share the CU TSM port");
}

static void shared_request_rate() {
    for (bool write : {false,true}) {
        for (int rate : {0,1,2,8}) {
            Memory port(8,128,64);
            port.requests_per_cycle = rate;
            for (int id=0;id<8;++id) check(port.enqueue(id,16,0,0,write),"TSM enqueue");
            int last = -1, count = 0;
            for (int cycle=0;cycle<20;++cycle) {
                auto done = port.step(cycle);
                if (!done.empty()) last = cycle;
                count += done.size();
            }
            int expected = rate == 1 ? 16 : rate == 2 ? 12 : 9;
            check(count == 8 && last == expected,"incorrect TSM request/byte service");
        }
    }
}

static void dynamic_block_dispatch() {
    for (auto [dynamic,pinned] : {std::pair{false,false}, std::pair{true,false},
                                 std::pair{false,true}, std::pair{true,true}}) {
        auto cfg = load_device_profile(DeviceArch::PPU15);
        cfg.num_sms = 2;
        cfg.architecture.dynamic_blocks = dynamic;
        cfg.silence_mode = true;
        DAG dag;
        for (int block=0;block<4;++block) {
            int work = block % 2 ? 128 : 128000;
            auto* node = add(dag,"ppu15.add",VectorWork{work},0,Tile(0,0,1,work),block);
            node->data_type = DataType::FP32;
            if (pinned) node->sm_id = block % 2;
            dag.block_resources[block] = {1,1024,262144};
        }
        for (int block=0;block<4;++block) {
            auto* load = add(dag,"ppu15.vector_load",TransferWork{OpType::LD_DRAM2REG},0,Tile(0,0,1,8),block);
            load->depends_on = {block};
        }
        Simulator sim(&dag,cfg,true);
        run(sim);
        check(dynamic && !pinned ? sim.cycle < 1700 : sim.cycle > 1900,"imbalanced blocks not dynamically dispatched");
        check(dag.nodes[2]->sm_id == (dynamic && !pinned ? 1 : 0),"wrong final block owner");
        for (auto* node : dag.nodes)
            check(sim.node_id_to_sm[node->id] == node->sm_id &&
                  sim.node_id_to_sp[node->id]->sp_scheduler->node_dict.at(node->id) == node,"stale event route");
        for (int block=0;block<4;++block) {
            auto* load = dag.nodes[4+block];
            check(load->sm_id == dag.nodes[block]->sm_id && load->start > dag.nodes[block]->end &&
                  load->global_request_bytes == 16,"moved block lost dependencies or memory traffic");
        }
    }
    auto cfg = profile();
    cfg.architecture.dynamic_blocks = true;
    cfg.architecture.capacity.shared_bytes = 128;
    DAG dag;
    for (int block=0;block<3;++block) {
        add(dag,"vec",VectorWork{8},0,Tile(0,0,1,8),block);
        dag.block_resources[block] = {1,0,block == 1 ? 128 : 64};
    }
    Simulator sim(&dag,cfg,true);
    check(sim.simulated_gpu->sms[0]->resident_tb_ids == std::set<int>({0,2}),"large waiting block blocked a fitting block");
    auto searches = sim.simulated_gpu->dispatch_searches;
    sim.simulated_gpu->dispatch_blocks(0);
    check(sim.simulated_gpu->dispatch_searches == searches,"unchanged capacity repeated the pending grid search");
    run(sim);

    // A dispatch deadline must wake the search even when resources did not
    // change in that cycle. All three blocks fit individually on this CU.
    cfg.max_concurrent_blocks_per_sm = 1;
    cfg.block_schedule_latency_cycles = 7;
    DAG delayed;
    for (int block=0;block<3;++block) {
        add(delayed,"vec",VectorWork{8},0,Tile(0,0,1,8),block);
        delayed.block_resources[block] = {1,0,64};
    }
    Simulator delayed_sim(&delayed,cfg,true);
    run(delayed_sim);
    int retired = -1;
    for (const auto& event : delayed_sim.simulated_gpu->sms[0]->residency) {
        if (!event.admitted) retired = event.cycle;
        else if (event.block > 0)
            check(event.cycle == retired + 7,"cached admission missed a dispatch deadline");
    }
}

int main(int argc, char** argv) {
    if (argc == 2) {
        const std::map<std::string,void(*)()> cases{
            {"shared_duplex_budget",shared_duplex_budget},
            {"repeated_writeback_batches",repeated_writeback_batches},
            {"bounded_cache_flow",bounded_cache_flow}, {"shared_request_rate",shared_request_rate},
            {"dynamic_block_dispatch",dynamic_block_dispatch},
            {"issue_release_timing",issue_release_timing}, {"tsm_bank_words",tsm_bank_words},
            {"dynamic_collectives",dynamic_collectives}, {"write_miss_policy", [] { write_miss_policy(); cache_byte_budget(); }},
            {"local_cache_fabric",[] { local_cache_fabric(128); local_cache_fabric(16); }},
            {"global_payload_service",global_payload_service},
            {"global_payload_replay",global_payload_replay},
            {"effective_cache_ranges",effective_cache_ranges},
            {"partial_writeback",partial_writeback}, {"copy_backpressure",copy_backpressure},
            {"kvd_cache_hierarchy",kvd_cache_hierarchy},
            {"work_validation",work_validation}, {"cooperative_timing",cooperative_timing},
            {"slot_reuse",slot_reuse}, {"destination_port",destination_port},
            {"ppu_gemm_dependencies",ppu_gemm_dependencies}, {"dram_service",dram_service},
            {"fu_arbitration",[] { fu_arbitration(); fu_batch_and_collective_trace(); }}, {"output_write_timing",output_write_timing}};
        cases.at(argv[1])();
        return 0;
    }
    queue_contention(2,true);
    queue_contention(1,false);
    instruction_validation();
    check(grouped_matrix(16) == 16 && grouped_matrix(8) == 24, "K step instruction count");
    check(copy_span(256) - copy_span(64) == 24, "copy byte rate");
    strided_and_bypass();
    timing();
    placement();
    for (const std::string kind : {"VectorALU","Tensor","CopyCommand"})
        check(issue_gap(kind,1) > 0 && issue_gap(kind,2) == 0, "FU sharing for " + kind);
    int reuse = reuse_cycle(13,3,false);
    check(reuse_cycle(80,3,false) == reuse, "result latency blocked slot reuse");
    check(reuse_cycle(80,3,true) > reuse, "barrier did not wait for results");
    check(reuse_cycle(13,30,false) > reuse, "later data arrival did not delay consumers");
    cache_paths();
    gemm_coverage();
}
