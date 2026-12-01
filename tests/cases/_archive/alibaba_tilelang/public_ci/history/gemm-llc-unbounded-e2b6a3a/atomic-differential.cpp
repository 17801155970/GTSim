#include "memory.h"
#include <random>
using namespace GTSim;
int main() {
  for(int limit : {2,16,1000000}) for(int seed=0;seed<8;++seed) {
    std::mt19937 rng(seed);
    L2Cache c(4096,128,3,64,32,16,false,32,20,1300,1300,0,true);
    c.inflight_limit=limit;
    std::vector<std::unique_ptr<DAGNode>> nodes;
    std::vector<GlobalMemoryRequest> reqs;
    std::vector<bool> started(384,false);
    for(int i=0;i<384;++i) {
      nodes.emplace_back(std::make_unique<DAGNode>(i,"atomic","ppu15.atomic_add",TransferWork{OpType::ST_REG2DRAM},0,Tile(0,0,1,1),DataType::FP32));
      nodes.back()->atomic_add=true;
      nodes.back()->atomic_elements_per_cycle=1+rng()%8;
      nodes.back()->atomic_tail_cycles=rng()%100;
      CacheByteRanges ranges;
      int bytes=4*(1+rng()%4);
      if(i%3) {int p=4*(rng()%20); ranges={{p,p+bytes}}; if(i%5==0) ranges.push_back({p+bytes+4,p+bytes+8});}
      reqs.push_back({{int(rng()%3),std::int64_t(rng()%12)*128},bytes,ranges});
    }
    int done=0;
    for(int cycle=0;cycle<50000 && done<384;++cycle) {
      for(int id:c.step(cycle)) {std::cout<<limit<<':'<<seed<<':'<<cycle<<" D "<<id<<'\n'; ++done;}
      int attempts=0;
      for(int i=0;i<384 && attempts<16;++i) if(!started[i]) {
        auto a=c.enqueue_source_request_result(*nodes[i],true,reqs[i]);
        std::cout<<limit<<':'<<seed<<':'<<cycle<<" A "<<i<<' '<<int(a)<<'\n';
        started[i]=a==Admission::Accepted; ++attempts;
      }
    }
    if(done!=384) return 2;
    std::cout<<"END "<<c.request_bytes<<' '<<c.outstanding_requests<<' '<<c.peak_requests<<' '<<c.inflight_full_cycles<<' '<<c.ingress_full_cycles<<'\n';
  }
}
