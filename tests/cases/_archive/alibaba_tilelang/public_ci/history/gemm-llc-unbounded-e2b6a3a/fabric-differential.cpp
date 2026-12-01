#include "shared_bandwidth.h"
#include <random>
#include <iostream>
#include <iomanip>
using namespace GTSim;
int main() {
  std::cout<<std::setprecision(10);
  for(int seed=0;seed<24;++seed) {
    std::mt19937 rng(seed);
    SharedBandwidth p(10,seed%2?101:2048,256,128,512,3);
    p.trace_enabled=true;
    std::array<SharedBandwidth::Ready,4> conditions;
    for(int g=0;g<4;++g) conditions[g]=[g](int t){return t>=700 || (t+g*7)%23<11;};
#ifdef GROUPED_GATE
    std::array<SharedBandwidth::Gate,4> gates;
    for(int g=0;g<4;++g) gates[g]=std::make_shared<const SharedBandwidth::Ready>(conditions[g]);
#endif
    int count=0,issued=0;
    for(int t=0;t<30000 && (t<100 || p.busy());++t) {
      if(t<100) for(int j=0;j<3;++j) {
        int e=rng()%10,d=rng()%2,bytes=4*(1+rng()%1024),g=rng()%5,id=issued++;
        auto done=[&,id](int c){++count;std::cout<<seed<<" D "<<id<<' '<<c<<'\n';};
#ifdef GROUPED_GATE
        p.enqueue_gated(e,d,bytes,g==4?SharedBandwidth::Gate{}:gates[g],done);
#else
        p.enqueue(e,d,bytes,g==4?SharedBandwidth::Ready{}:conditions[g],done);
#endif
      }
      p.step(t);
    }
    if(p.busy() || count!=issued) return 2;
    for(auto x:p.trace) std::cout<<seed<<" T "<<x.cycle<<' '<<x.endpoint<<' '<<x.read_demand<<' '<<x.write_demand<<' '<<x.read_bytes<<' '<<x.write_bytes<<' '<<x.blocked<<'\n';
    for(auto x:p.stats) std::cout<<seed<<" S "<<x.read_bytes<<' '<<x.write_bytes<<' '<<x.active_cycles<<' '<<x.wait_cycles<<' '<<x.blocked_cycles<<'\n';
  }
}
