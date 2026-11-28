#include "memory.h"
#include <iostream>
#include <numeric>

using namespace GTSim;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static void near(double a,double b) { if (std::abs(a-b)>1e-6) throw std::runtime_error("byte grant mismatch: "+std::to_string(a)+" != "+std::to_string(b)); }

static void port_tests() {
    for (int n : {1,4,10}) {
        SharedBandwidth port(n,2048,256,0,2048,0);
        for (int e=0;e<n;++e) port.enqueue(e,false,1000000,{},[](int){});
        for (int t=0;t<1000;++t) port.step(t);
        for (auto& s:port.stats) near(s.read_bytes,1000*std::min(256.0,2048.0/n));
    }
    // Six endpoints exhaust exactly 4096 B in the first 20 cycles. Endpoint 0
    // then consumes its remaining 6144 B in 24 cycles, with no clock reservation.
    SharedBandwidth shrinking(10,2048,256,0,2048,3);
    int finish=-1;
    shrinking.enqueue(0,false,10240,{},[&](int t){finish=t;});
    for(int e=1;e<10;++e) shrinking.enqueue(e,false,e<4?100000:4096,{},[](int){});
    for(int t=0;t<20;++t) shrinking.step(t);
    near(shrinking.stats[0].read_bytes,4096);
    for(int t=20;t<=47;++t) shrinking.step(t);
    near(shrinking.stats[0].read_bytes,10240); check(finish==47,"44 service cycles plus one propagation delay");
    SharedBandwidth growing(10,2048,256,0,2048,0);
    for(int e=0;e<4;++e) growing.enqueue(e,false,100000,{},[](int){});
    for(int t=0;t<20;++t) growing.step(t);
    near(growing.stats[0].read_bytes,5120);
    for(int e=4;e<10;++e) growing.enqueue(e,false,100000,{},[](int){});
    for(int t=20;t<40;++t) growing.step(t);
    near(growing.stats[0].read_bytes,9216);
    // Splitting and endpoint insertion order cannot buy additional weight.
    for(bool reverse:{false,true}) {
        SharedBandwidth split(10,2048,256,0,2048,0);
        for(int i=0;i<10;++i) {
            int e=reverse?9-i:i;
            int pieces=e==0?1000:1;
            for(int p=0;p<pieces;++p) split.enqueue(e,false,100000/pieces,{},[](int){});
        }
        for(int t=0;t<100;++t) split.step(t);
        for(auto& s:split.stats) near(s.read_bytes,20480);
    }
    SharedBandwidth ready(10,2048,256,0,2048,0);
    for(int e=0;e<10;++e) ready.enqueue(e,false,e==0?16:100000,
        [e](int t){return e<4 || t>=10;},[](int){});
    ready.step(0); near(ready.stats[0].read_bytes,16);
    for(int e=1;e<4;++e) near(ready.stats[e].read_bytes,256);
    for(int e=4;e<10;++e) near(ready.stats[e].read_bytes,0);
    for(int t=1;t<11;++t) ready.step(t);
    for(int e=4;e<10;++e) near(ready.stats[e].read_bytes,2048.0/9);
    // A delayed destination cannot hold another endpoint's share. Idle cycles
    // cannot be spent by a later burst; writes share both global and CE budgets.
    SharedBandwidth mixed(2,100,80,30,40,0);
    mixed.enqueue(0,false,10000,{},[](int){});
    mixed.enqueue(0,true,10000,{},[](int){});
    mixed.enqueue(1,true,10000,{},[](int){});
    mixed.step(0);
    near(mixed.stats[0].read_bytes+mixed.stats[0].write_bytes+mixed.stats[1].write_bytes,100);
    near(mixed.stats[0].write_bytes+mixed.stats[1].write_bytes,40);
    check(mixed.stats[0].write_bytes<=30 && mixed.stats[1].write_bytes<=30,"write direction cap");
    SharedBandwidth idle(1,2048,256,0,2048,0);
    for(int t=0;t<100;++t) idle.step(t);
    idle.enqueue(0,false,4096,{},[](int){}); idle.step(100);
    near(idle.stats[0].read_bytes,256);
    SharedBandwidth paused(2,512,512,0,512,0);
    paused.enqueue(0,false,4096,[](int t){return t<5 || t>=10;},[](int){});
    paused.enqueue(1,false,10000,{},[](int){});
    for(int t=0;t<10;++t) paused.step(t);
    near(paused.stats[0].read_bytes,1280); near(paused.stats[1].read_bytes,3840);
    paused.step(10); near(paused.stats[0].read_bytes,1536);
    // Oldest-ready bypass prevents a capacity-dependent request from trapping
    // the background transfer whose completion makes that request ready.
    SharedBandwidth bypass(1,128,128,0,128,0);
    bool released=false;
    bypass.enqueue(0,true,128,[&](int){return released;},[](int){});
    bypass.enqueue(0,true,128,{},[&](int){released=true;});
    for(int t=0;t<4;++t) bypass.step(t);
    check(!bypass.busy() && released,"blocked request deadlocked writeback");
}

static L2Cache cache(int capacity=65536, int latency=0) {
    L2Cache result(capacity,128,latency,2048,2048,4096,false,2048,40,1300,1300,0,true);
    result.inflight_limit=4096;
    result.write_miss=WriteMissPolicy::AllocateWrittenBytes;
    result.configure_fabric(10,256,0,0);
    return result;
}
static void drain(L2Cache& c,int& clock) {
    for(int limit=clock+5000;c.busy() && clock<limit;++clock) {
        auto done=c.step(clock); c.deliver_fills(done,clock);
    }
    check(!c.busy(),"cache/fabric did not drain");
}
static void cache_tests() {
    auto llc=cache(); int clock=0;
    for(int ce=0;ce<10;++ce) for(int i=0;i<32;++i)
        check(llc.enqueue_transaction_key(ce*32+i,{ce,std::uint64_t(i*128)},true,128,false,{{0,128}},false,ce),"enqueue warm store");
    drain(llc,clock);
    for(auto& s:llc.fabric->stats) s={};
    for(int ce=0;ce<10;++ce) for(int i=0;i<32;++i)
        check(llc.enqueue_transaction_key(ce*32+i,{ce,std::uint64_t(i*128)},false,128,false,{{0,128}},false,ce),"enqueue hit");
    drain(llc,clock);
    for(auto& s:llc.fabric->stats) near(s.read_bytes,4096);
    near(llc.downstream_read_bytes,0);
    check(llc.read_hits==320,"warm LLC reads should hit");

    auto cold=cache(); clock=0;
    cold.enqueue_transaction_key(0,{0,0},false,128,false,{{0,128}},false,0);
    for(;clock<40;++clock) cold.step(clock);
    near(cold.fabric->stats[0].read_bytes,0); // HBM latency is not NoC demand.
    drain(cold,clock); near(cold.fabric->stats[0].read_bytes,128);
    near(cold.downstream_read_bytes,128);

    // Dirty-byte ownership survives overlapping stores, partial writeback
    // batches and acknowledgements. No background traffic bypasses the port.
    auto dirty=cache(128); dirty.writeback_limit_bytes=32; clock=0;
    dirty.enqueue_transaction_key(0,{0,0},true,128,false,{{0,128}},false,0); drain(dirty,clock);
    dirty.enqueue_transaction_key(1,{0,0},true,64,false,{{64,128}},false,1); drain(dirty,clock);
    dirty.enqueue_transaction_key(2,{0,128},true,128,false,{{0,128}},false,2); drain(dirty,clock);
    near(dirty.fabric->stats[0].write_bytes,192);
    near(dirty.fabric->stats[1].write_bytes,128);
    near(dirty.fabric->stats[2].write_bytes,128);
    check(dirty.downstream_writeback_bytes==128 && dirty.completed_downstream_writeback_bytes==128,
          "writeback conservation");
    check(dirty.peak_writeback_bytes<=32 && dirty.writeback_bytes==0,"bounded writeback acknowledgement");

    // Upstream cache hits do not enter LLC/Fabric; misses return through it once.
    auto device=cache();
    L2Cache local(256,128,2,1024,256,64,false,2048,40,1300,1300,256,true);
    local.endpoint=3; local.downstream=&device; clock=0;
    auto drive=[&] {
        int end=clock+5000;
        while((local.busy() || device.busy()) && clock<end) {
            auto d=device.step(clock); device.deliver_fills(d,clock);
            auto l=local.step(clock); local.deliver_fills(l,clock); ++clock;
        }
        check(!local.busy() && !device.busy(),"hierarchy stalled");
    };
    local.enqueue_transaction_key(0,{0,0},false,128,false,{{0,128}}); drive();
    near(device.fabric->stats[3].read_bytes,128);
    local.enqueue_transaction_key(1,{0,0},false,128,false,{{0,128}}); drive();
    near(device.fabric->stats[3].read_bytes,128);
    check(local.read_hits==1,"upstream hit not preserved");
}

int main() {
    try { port_tests(); cache_tests(); std::cout << "dynamic CE fabric and cache integration passed\n"; }
    catch(const std::exception& error) { std::cerr << error.what()<<'\n'; return 1; }
}
