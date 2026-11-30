#include "memory_retry.h"
#include <iostream>
#include <random>
#include <stdexcept>

using namespace GTSim;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

static void queue_order(bool issue_limit) {
    Memory ports[] = {{3,128,1},{7,128,1},{2,128,1}};
    DAGNode node(0,"test","", "",0,{},0,Tile(0,0,1,1));
    MemoryRetryQueue scan, grouped;
    std::mt19937 rng(81);
    for (int i=0;i<500;++i) {
        MemoryRequest request;
        request.node=&node;
        request.port=&ports[rng()%3];
        request.write=rng()%2;
        request.ready_cycle=rng()%19;
        request.bytes=i; // A stable request identifier for this scheduling oracle.
        scan.push(request); grouped.push(request);
    }
    std::vector<std::pair<int,int>> reference, actual;
    for (int mode=0;mode<2;++mode) {
        auto& queue=mode ? grouped : scan;
        auto& log=mode ? actual : reference;
        for (int cycle=0;cycle<2000 && !queue.empty();++cycle) {
            int budget=3;
            std::map<decltype(MemoryRequest{}.admission_group()),int> capacities;
            queue.drain(cycle,mode,[&](const MemoryRequest& request) {
                if (issue_limit && !budget) return Admission::IssueLimit;
                // Deterministic release, separate read/write queues, and a
                // request-specific conflict that must not block its successors.
                auto& used=capacities[request.admission_group()];
                if (cycle%7 || used>=2) return Admission::IngressFull;
                if (request.bytes%5==0 && cycle<35) return Admission::AddressConflict;
                ++used; --budget;
                log.emplace_back(cycle,request.bytes);
                return Admission::Accepted;
            });
        }
        check(queue.empty(),"retry queue did not drain");
    }
    check(reference==actual,"grouping changed admission cycle/order");
    check(grouped.statistics.attempted*5<scan.statistics.attempted,"capacity grouping did not skip scans");
    check(grouped.statistics.eligible==scan.statistics.eligible,"logical retry accounting changed");
    check(grouped.statistics.eligible==grouped.statistics.attempted+grouped.statistics.capacity_skipped+
          grouped.statistics.issue_limit_skipped,"retry accounting does not conserve checks");
}

static void admission_reasons() {
    L2Cache cache(4096,128,3,64,64,2,false,32,20,1300,1300,0,true);
    cache.inflight_limit=4;
    DAGNode a(0,"a","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32);
    auto b=a; b.id=1;
    a.atomic_add=b.atomic_add=true;
    GlobalMemoryRequest first{{0,0},4,{{0,4}}}, second{{0,0},4,{{4,8}}};
    check(cache.enqueue_source_request_result(a,true,first)==Admission::Accepted,"first atomic failed");
    check(cache.enqueue_source_request_result(b,true,first)==Admission::AddressConflict,"missing address conflict");
    check(cache.enqueue_source_request_result(b,true,second)==Admission::Accepted,"disjoint atomic blocked");
    check(cache.enqueue_source_request_result(b,true,first)==Admission::IngressFull,"missing ingress cause");
    cache.inflight_limit=2;
    check(cache.enqueue_source_request_result(b,true,first)==Admission::AtomicSlotsFull,"missing atomic slots cause");
    b.atomic_add=false;
    check(cache.enqueue_source_request_result(b,true,first)==Admission::InflightFull,"missing inflight cause");
}

int main() {
    queue_order(false); queue_order(true); admission_reasons();
    std::cout << "retry capacity grouping, deadlines, conflicts and sequence passed\n";
}
