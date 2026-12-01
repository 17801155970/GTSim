#include "memory.h"
#include <iostream>
#include <stdexcept>
using namespace GTSim;
struct Hierarchy {
    L2Cache llc{4096,128,10,128,128,16,false,128,30,1300,1300};
    L2Cache ce{1024,128,5,128,128,16,false,128,30,1300,1300};
    L2Cache kvd{256,128,2,128,128,16,false,128,30,1300,1300};
    int cycle=0;
    Hierarchy() {
        kvd.downstream=&ce; ce.downstream=&llc;
        kvd.write_miss=ce.write_miss=WriteMissPolicy::WriteThrough;
        llc.write_miss=WriteMissPolicy::AllocateWrittenBytes;
    }
    void access(int id, bool write, int address, int bytes) {
        if (!kvd.enqueue_transaction_key(id,{0,static_cast<std::uint64_t>(address)},write,bytes))
            throw std::runtime_error("enqueue failed");
        const int deadline=cycle+1000;
        for (;cycle<deadline;++cycle) {
            auto a=llc.step(cycle); llc.deliver_fills(a,cycle);
            auto b=ce.step(cycle); ce.deliver_fills(b,cycle);
            auto c=kvd.step(cycle); kvd.deliver_fills(c,cycle);
            if (std::find(c.begin(),c.end(),id)!=c.end()) {++cycle;return;}
        }
        throw std::runtime_error("timeout");
    }
};
int main() {
    Hierarchy cold;
    cold.access(0,false,0,16);
    std::cout<<"cold_read_16: KVD_request="<<cold.kvd.request_bytes
             <<" KVD_to_L2="<<cold.kvd.downstream_read_bytes
             <<" L2_to_LLC="<<cold.ce.downstream_read_bytes
             <<" HBM_read="<<cold.llc.downstream_read_bytes<<'\n';
    cold.access(1,false,64,16);
    std::cout<<"read_unrequested_16_at_64: KVD_hits="<<cold.kvd.read_hits
             <<" cumulative_HBM_read="<<cold.llc.downstream_read_bytes<<'\n';
    Hierarchy store;
    store.access(0,true,0,16);
    std::cout<<"cold_store_16: HBM_read="<<store.llc.downstream_read_bytes<<'\n';
    store.access(1,false,0,16);
    std::cout<<"read_back_same_16: LLC_hits="<<store.llc.read_hits
             <<" HBM_read="<<store.llc.downstream_read_bytes<<'\n';
}
