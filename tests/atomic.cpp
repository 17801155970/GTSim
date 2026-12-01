#include "memory.h"
#include <iostream>
using namespace GTSim;

static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

static int completion_span(int rate) {
    L2Cache cache(4096,128,3,64,64,32,false,32,20,1300,1300,0,true);
    check(cache.enqueue_transaction_key(100,{0,0},true,32),"warmup rejected");
    int cycle=0;
    for (;cycle<1000;++cycle) {
        auto done=cache.step(cycle);
        if (std::find(done.begin(),done.end(),100)!=done.end()) break;
    }
    check(cycle<1000,"warmup did not drain");
    std::vector<std::unique_ptr<DAGNode>> nodes;
    for (int i=0;i<8;++i) {
        nodes.push_back(std::make_unique<DAGNode>(i,"atomic","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},
                                                0,Tile(0,0,1,1),DataType::FP32));
        auto& node=*nodes.back(); node.atomic_add=true; node.atomic_elements_per_cycle=rate;
        check(cache.enqueue_source_request(node,true,{{0,0},4,{{i*4,(i+1)*4}}}),"disjoint atomic rejected");
    }
    int count=0,first=-1,last=-1;
    for (++cycle;cycle<2000 && count<8;++cycle) for (int id:cache.step(cycle)) {
        check(id>=0 && id<8,"unexpected completion");
        if (first<0) first=cycle;
        last=cycle; ++count;
    }
    check(count==8,"throughput test did not drain");
    return last-first;
}

int main() {
    {
        // Different segment keys can describe the same physical bytes. Keep
        // disjoint subranges separate; holes do not become locked by indexing.
        L2Cache ranges(4096,128,3,64,64,32,false,32,20,1300,1300,0,true);
        DAGNode a(0,"ranges","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,2),DataType::FP32);
        DAGNode b(1,"probe","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32);
        for (auto* n : {&a,&b}) { n->atomic_add=true; n->atomic_elements_per_cycle=1; }
        check(ranges.enqueue_source_request(a,true,{{0,0},8,{{64,68},{80,84}}}),"multirange lock rejected");
        check(ranges.enqueue_source_request_result(b,true,{{0,64},4,{{0,4}}}) == Admission::AddressConflict,
              "alias across segment keys was not locked");
        check(ranges.enqueue_source_request(b,true,{{0,64},4,{{4,8}}}),"hole in atomic footprint was locked");
        int retired=0;
        for (int cycle=0;cycle<1000 && retired<2;++cycle) retired+=ranges.step(cycle).size();
        check(retired==2,"multirange writes did not retire");
        check(ranges.enqueue_source_request(b,true,{{0,64},4,{{0,4}}}),"multirange lock was not released");
    }
    // Different byte ranges in one line must not conflict. A repeated address
    // remains locked until BOTH cache phases complete, even after read return.
    L2Cache cache(4096, 128, 3, 64, 64, 16, false, 32, 20, 1300, 1300, 0, true);
    DAGNode a(0,"a","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32);
    DAGNode b(1,"b","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32);
    DAGNode c(2,"c","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32);
    for (auto* node : {&a,&b,&c}) {
        node->atomic_add=true; node->atomic_elements_per_cycle=1; node->atomic_tail_cycles=30;
    }
    GlobalMemoryRequest first{{0,0},4,{{0,4}}}, other{{0,0},4,{{4,8}}};
    check(cache.enqueue_source_request(a,true,first),"first atomic rejected");
    check(!cache.enqueue_source_request(b,true,first),"same address not locked");
    check(cache.enqueue_source_request(c,true,other),"disjoint address blocked");
    bool a_done=false, b_started=false, b_done=false, c_done=false;
    int finish_a=-1, finish_c=-1;
    for (int cycle=0;cycle<1000 && !b_done;++cycle) {
        auto done=cache.step(cycle);
        for (int id : done) {
            check(id>=0,"internal atomic phase leaked as node completion");
            if (id==0) { a_done=true; finish_a=cycle; }
            if (id==1) b_done=true;
            if (id==2) { c_done=true; finish_c=cycle; }
        }
        if (!b_started) {
            bool accepted=cache.enqueue_source_request(b,true,first);
            check(accepted==a_done,"atomic lock released before write acknowledgement");
            b_started=accepted;
        }
    }
    check(a_done && b_done && c_done,"RMW did not drain");
    check(std::abs(finish_a-finish_c)<10,"independent atomic ranges serialized through tail");
    check(a.global_request_bytes==8 && b.global_request_bytes==8 && c.global_request_bytes==8,"RMW must charge both phases");
    check(cache.request_bytes==24 && cache.outstanding_requests==0,"atomic byte accounting or queue leak");
    check(completion_span(8)==0 && completion_span(1)==7,
          "small requests must share fractional atomic service capacity");
    std::cout << "atomic range locks, RMW completion, effective bytes passed\n";
}
