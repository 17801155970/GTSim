#include "gemm_h100.h"
#include "gemm_ppu15.h"
#include "ppu15_isa.h"
#include "simulator.h"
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

static void local_cache_fabric() {
    for (int rate : {0, 64, 256}) {
        L2Cache llc(4096,128,1,4096,4096,32,false,4096,1,1000,1000);
        L2Cache first(1024,128,1,1024,256,16,false,4096,1,1000,1000,rate);
        L2Cache second(1024,128,1,1024,256,16,false,4096,1,1000,1000,rate);
        first.downstream = second.downstream = &llc;
        for (int line = 0; line < 4; ++line) {
            check(first.enqueue_transaction_key(line,{0,128ULL*line},false), "first CE enqueue");
            check(second.enqueue_transaction_key(5+line,{1,128ULL*line},false), "second CE enqueue");
        }
        check(first.enqueue_transaction_key(4,{0,0},false), "duplicate read enqueue");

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
            int span = rate == 64 ? 2 * line : rate == 256 ? line / 2 : 0;
            check(returned[line] == returned[0] + span, "read fills ignored the CE fabric budget");
            check(returned[5+line] == returned[line], "CEs did not have independent fabric budgets");
        }
        check(first.enqueue_transaction_key(9,{0,0},false), "warm read enqueue");
        step(16);
        step(17);
        check(returned[9] == 17 && first.hit_bytes == 128, "L2 hit was limited by fabric fill bandwidth");
        check(first.downstream_read_bytes == 512 && second.downstream_read_bytes == 512 &&
              llc.downstream_read_bytes == 1024, "fabric timing changed the physical traffic");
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

static int destination_run(CopyDestination mode, int bandwidth, bool compete) {
    auto cfg = profile();
    cfg.sram_bandwidth_bytes_per_cycle = bandwidth;
    cfg.architecture.async_load_destination = mode;
    cfg.architecture.dedicated_write_bytes_per_cycle = bandwidth;
    DAG dag;
    auto* copy = add(dag,"cp.dram2sram_tma",TransferWork{OpType::CP_DRAM2SRAM_TMA},0,Tile(0,0,1,2048));
    if (compete) {
        auto* store = add(dag,"st.reg2sram",TransferWork{OpType::ST_REG2SRAM},1,Tile(0,0,1,2048));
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

int main(int argc, char** argv) {
    if (argc == 2) {
        const std::map<std::string,void(*)()> cases{
            {"issue_release_timing",issue_release_timing}, {"tsm_bank_words",tsm_bank_words},
            {"dynamic_collectives",dynamic_collectives}, {"write_miss_policy", [] { write_miss_policy(); cache_byte_budget(); }},
            {"local_cache_fabric",local_cache_fabric},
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
