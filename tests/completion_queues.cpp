#include "memory.h"
#include <random>

using namespace GTSim;
void check(bool ok) { if (!ok) throw std::runtime_error("completion/lock differential failed"); }

void locks() {
    RangeLocks index;
    std::map<std::pair<int,std::uint64_t>,std::uint64_t> reference;
    std::mt19937 rng(98213);
    for (int i = 0; i < 20000; ++i) {
        int allocation = rng()%4;
        std::uint64_t begin = rng()%2048, end = begin+1+rng()%64;
        bool overlap = false;
        for (const auto& [key, limit] : reference)
            overlap |= key.first == allocation && key.second < end && begin < limit;
        check(index.overlaps(allocation,begin,end) == overlap);
        if (!overlap) { index.acquire(allocation,begin,end); reference[{allocation,begin}] = end; }
        if (!reference.empty() && rng()%3 == 0) {
            auto it = reference.begin(); std::advance(it,rng()%reference.size());
            index.release(it->first.first,it->first.second); reference.erase(it);
        }
    }
}

void completions() {
    for (bool shared : {false,true}) for (int request_rate : {0,1,3}) {
        Memory memory(3,17,9);
        memory.shared_duplex_budget = shared;
        memory.requests_per_cycle = request_rate;
        memory.memory_write_bandwidth = 11;
        memory.memory_write_queue_depth = 7;
        std::array<std::vector<std::pair<int,int>>,2> pending;
        std::mt19937 rng(9317);
        int id = 0;
        for (int cycle = 0; cycle < 3000; cycle += 1 + rng()%3) {
            // Original vector-filter semantics, including calls skipping cycles.
            std::vector<int> expected;
            for (auto& queue : pending) {
                queue.erase(std::remove_if(queue.begin(),queue.end(),[&](auto item) {
                    if (item.second > cycle) return false;
                    expected.push_back(item.first); return true;
                }),queue.end());
            }
            check(memory.step(cycle) == expected);
            for (int n = rng()%16; n > 0; --n) {
                bool write = rng()%2;
                bool available = pending[write].size() < std::size_t(write ? 7 : 9);
                check(memory.is_full(write) == !available);
                bool accepted = memory.enqueue(id,1+rng()%256,cycle,rng()%8,write);
                check(accepted == available);
                if (accepted) {
                    auto& queue = write ? memory.memory_write_queue : memory.memory_queue;
                    pending[write].push_back({id,std::get<2>(queue.back())});
                    ++id;
                }
            }
        }
        std::vector<int> expected;
        for (const auto& queue : pending) for (auto item : queue) expected.push_back(item.first);
        check(memory.step(100000) == expected);
    }
}

int main() { locks(); completions(); }
