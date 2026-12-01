#include "/mnt/e/ppu/GTSim-ppu/include/memory.h"
#include <iostream>
#include <set>
using namespace GTSim;
int main(){
 for(int limit : {7,17,32,48,60,64,96,127,256}) {
  L2Cache c(128,128,1,128,128,16,false,128,50,1000,1000,0,true);
  c.write_miss=WriteMissPolicy::AllocateWrittenBytes;
  c.writeback_limit_bytes=limit;
  std::set<int> done;
  for(int t=0;t<3000;++t){
   if(t==0)c.enqueue_transaction_key(0,{0,0},true,16);
   if(t==2)c.enqueue_transaction_key(1,{0,128},true,16);
   if(t==4)c.enqueue_transaction_key(2,{0,0},true,128);
   if(t==6)c.enqueue_transaction_key(3,{0,256},true,16);
   for(int id:c.step(t)){done.insert(id);std::cout<<"limit="<<limit<<" done="<<id<<" cycle="<<t<<"\n";}
  }
  std::cout<<"RESULT limit="<<limit<<" done="<<done.size()<<" outstanding="<<c.outstanding_requests<<" wb_current="<<c.writeback_bytes<<" wb_sent="<<c.downstream_writeback_bytes<<" wb_done="<<c.completed_downstream_writeback_bytes<<"\n";
 }
}

