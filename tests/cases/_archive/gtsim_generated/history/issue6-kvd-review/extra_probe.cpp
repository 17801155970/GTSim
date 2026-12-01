#include "memory.h"
#include <iostream>
using namespace GTSim;
int main() {
    for (int bytes : {16,128}) {
        Memory port(8,128,64);
        for (int i=0;i<8;++i) port.enqueue(i,bytes,0,0,true);
        std::cout<<"TSM 8x"<<bytes<<"B last_done="<<port.memory_write_occupied_until<<"\n";
    }
    Memory bulk(8,128,64);
    bulk.enqueue(0,128,0,0,true);
    std::cout<<"TSM 1x128B last_done="<<bulk.memory_write_occupied_until<<"\n";
    // A one-entry ingress queue is serviced each cycle, while every miss
    // remains outstanding for at least 500 cycles.
    L2Cache cold(128,128,1,128,128,1,false,1,500,1000,1000,0,true);
    int accepted=0, finished=0;
    for (int cycle=0;cycle<100;++cycle) {
        accepted += cold.enqueue_transaction_key(cycle,{0,128ULL*cycle},false,16);
        finished += cold.step(cycle).size();
    }
    std::cout<<"READ depth=1 accepted="<<accepted<<" finished="<<finished
             <<" pending="<<accepted-finished<<" downstream="<<cold.downstream_read_bytes<<"\n";
    L2Cache store(128,128,1,128,128,1,false,1,500,1000,1000,0,true);
    store.write_miss=WriteMissPolicy::AllocateWrittenBytes;
    accepted=finished=0;
    for (int cycle=0;cycle<100;++cycle) {
        accepted += store.enqueue_transaction_key(cycle,{0,128ULL*cycle},true,128);
        finished += store.step(cycle).size();
    }
    std::cout<<"STORE depth=1 capacity=128 accepted="<<accepted<<" finished="<<finished
             <<" writeback_generated="<<store.downstream_writeback_bytes
             <<" writeback_completed="<<store.completed_downstream_writeback_bytes<<"\n";
}
