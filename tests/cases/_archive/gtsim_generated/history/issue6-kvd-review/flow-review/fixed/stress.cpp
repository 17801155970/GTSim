#include "/mnt/e/ppu/GTSim-ppu/include/memory.h"
#include <random>
#include <set>
#include <stdexcept>
using namespace GTSim;
int main() {
    int runs = 0;
    for (int limit : {7,17,60,96,127,256})
    for (int seed=0;seed<8;++seed)
    for (bool layered : {false,true}) {
        L2Cache cache(256,128,1,64,64,3,false,16,13,1000,1000,0,true);
        L2Cache lower(128,128,2,32,32,2,false,8,17,1000,1000,0,true);
        cache.write_miss = lower.write_miss = WriteMissPolicy::AllocateWrittenBytes;
        cache.writeback_limit_bytes = lower.writeback_limit_bytes = limit;
        cache.inflight_limit = 4;
        lower.inflight_limit = 3;
        if (layered) cache.downstream = &lower;
        std::mt19937 rng(seed);
        struct Request { CacheLineKey key; bool write; int bytes; };
        std::vector<Request> requests;
        for (int id=0;id<48;++id) {
            int offset = rng()%64;
            requests.push_back({{0,128*(rng()%4)+offset},rng()%3!=0,int(1+rng()%(128-offset))});
        }
        int sent=0;
        std::set<int> done;
        for (int cycle=0;cycle<20000;++cycle) {
            if (sent<48) {
                auto r=requests[sent];
                if (cache.enqueue_transaction_key(sent,r.key,r.write,r.bytes)) ++sent;
            }
            if (layered) {
                auto finished = lower.step(cycle);
                lower.deliver_fills(finished,cycle);
            }
            for (int id : cache.step(cycle))
                if (id<0 || id>=sent || !done.insert(id).second) throw std::runtime_error("invalid completion");
            for (auto* c : {&cache,&lower}) {
                if (c->writeback_bytes<0 || c->writeback_bytes>limit || c->outstanding_requests<0 ||
                    c->outstanding_requests>c->inflight_limit ||
                    c->downstream_writeback_bytes-c->completed_downstream_writeback_bytes !=
                    static_cast<std::uint64_t>(c->writeback_bytes)) throw std::runtime_error("accounting invariant");
            }
        }
        if (done.size()!=48 || cache.outstanding_requests || cache.writeback_bytes ||
            lower.outstanding_requests || lower.writeback_bytes) {
            std::cerr<<"limit="<<limit<<" seed="<<seed<<" layered="<<layered<<" done="<<done.size()<<'\n';
            throw std::runtime_error("did not drain");
        }
        ++runs;
    }
    std::cout << runs << " seeded mixed-access runs passed\n";
}
