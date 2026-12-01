#include "memory.h"
#include <iostream>
#include <numeric>
#include <random>
#include <set>
using namespace GTSim;
int main(int argc, char**) {
  // Independent mixed-traffic/cache-pressure exercise, all addresses unique.
  for (int cap : {128, 256, 1024}) for (int wb : {16, 128, 256}) {
    L2Cache cache(cap,128,3,2048,2048,64,false,512,20,1300,1600,0,true);
    cache.inflight_limit=64; cache.writeback_limit_bytes=wb;
    cache.write_miss=argc>1 ? WriteMissPolicy::Allocate : WriteMissPolicy::AllocateWrittenBytes;
    cache.configure_fabric(10,256,0,2);
    cache.fabric->trace_enabled=true;
    int submitted=0, completed=0, cycle=0;
    std::set<int> done;
    for (; cycle<200000 && (submitted<400 || cache.busy()); ++cycle) {
      for (int batch=0;batch<7 && submitted<400;++batch) {
        bool write=submitted%3 != 0;
        if (!cache.enqueue_transaction_key(submitted,{0,std::uint64_t(submitted*128)},write,
                   128,false,{{0,128}},false,submitted%10)) break;
        ++submitted;
      }
      auto retired=cache.step(cycle); cache.deliver_fills(retired,cycle);
      for (int id:retired) {
        if (!done.insert(id).second) throw std::runtime_error("duplicate completion");
        ++completed;
      }
    }
    double read=0,write=0;
    for(auto &s:cache.fabric->stats) { read+=s.read_bytes;write+=s.write_bytes; }
    std::cout << "capacity="<<cap<<" writeback="<<wb<<" cycles="<<cycle
      <<" completed="<<completed<<" pending="<<cache.busy()<<" reads="<<read
      <<" writes="<<write<<" expected_writes="<<266*128+cache.downstream_writeback_bytes<<"\n";
    if (cache.busy() || completed!=400 || std::abs(read-134*128)>1e-5 ||
        std::abs(write-(266*128+cache.downstream_writeback_bytes))>1e-5)
      throw std::runtime_error("cache/fabric stress conservation failed");
    std::map<int,double> total;
    for(auto &s:cache.fabric->trace) {
      if(s.read_bytes>256+1e-7) throw std::runtime_error("CE cap exceeded");
      total[s.cycle]+=s.read_bytes+s.write_bytes;
    }
    for(auto &[t,bytes]:total) if(bytes>2048+1e-7) throw std::runtime_error("shared cap exceeded");
  }
}
