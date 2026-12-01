#include "pipeline.h"
#include "memory.h"
#include <iostream>
using namespace GTSim;
int main(){
 for(int lat:{8,30}){Memory m(lat,128,64);m.requests_per_cycle=0;m.enqueue(0,4096,0,0,false);m.enqueue(1,4096,0,0,true);std::cout<<"TSM latency="<<lat<<" read4096="<<m.memory_occupied_until<<" write4096="<<m.memory_write_occupied_until<<"\n";}
 for(int count:{1,2,32}){Pipeline p("SIMD",0,128,128);p.work_rate=true;double service=0;int admitted=0;while(p.can_issue(0)){p.issue_work(admitted++,0,count,256,0,&service);}std::cout<<"SIMD rate256 node_elements="<<count<<" admitted_elements_cycle0="<<admitted*count<<" charged_service="<<service<<"\n";}
}
