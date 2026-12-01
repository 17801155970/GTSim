from pathlib import Path
import shutil,json,difflib,hashlib
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
repo=r/'fabric-optimized-repo'
assert not repo.exists()
shutil.copytree(r/'optimized-repo',repo)
p=repo/'include/shared_bandwidth.h'; original=p.read_text(); s=original
s=s.replace('#include <map>','#include <map>\n#include <memory>\n#include <cstdint>')
s=s.replace('    using Complete = std::function<void(int)>;', '    using Complete = std::function<void(int)>;\n    using Gate = std::shared_ptr<const Ready>;')
start=s.index('    void enqueue('); end=s.index('    void step(',start)
s=s[:start]+'''    void enqueue(int endpoint, bool write, int bytes, Ready ready, Complete complete) {
        enqueue_gated(endpoint, write, bytes,
            ready ? std::make_shared<const Ready>(std::move(ready)) : Gate{}, std::move(complete));
    }
    // Sharing a Gate explicitly declares the same pure readiness predicate.
    // A gate is evaluated once per step; requests retain global FIFO order
    // among ready requests in each endpoint/direction.
    void enqueue_gated(int endpoint, bool write, int bytes, Gate gate, Complete complete) {
        if (endpoint < 0 || endpoint >= static_cast<int>(queues.size()) || bytes <= 0)
            throw std::invalid_argument("invalid shared bandwidth endpoint or byte count");
        auto& group = queues[endpoint][write][gate.get()];
        group.gate = std::move(gate);
        group.whole_bytes += bytes;
        group.jobs.push_back({double(bytes), bytes, next_order++, std::move(complete)});
    }
    bool busy() const {
        if (!deliveries.empty()) return true;
        for (const auto& endpoint : queues)
            for (const auto& groups : endpoint) if (!groups.empty()) return true;
        return false;
    }
''' + s[end:]
start=s.index('                // Oldest-ready'); end=s.index('                queued[e][d]',start)
s=s[:start]+'''                for (auto& [key, group] : queues[e][d]) {
                    group.eligible = !group.gate || (*group.gate)(cycle);
                    if (!group.eligible) { blocked[e] = true; continue; }
                    const auto& head = group.jobs.front();
                    // Only the head may be partially served. Integer accounting
                    // for all other jobs avoids accumulated subtraction error.
                    demand[e][d] += double(group.whole_bytes - head.original_bytes) + head.remaining;
                }
''' + s[end:]
start=s.index('                auto& queue = queues[e][d];'); end=s.index('\n            }',start)
s=s[:start]+'''                auto& groups = queues[e][d];
                double bytes = grant[e][d];
                while (bytes > epsilon) {
                    auto oldest = groups.end();
                    for (auto it = groups.begin(); it != groups.end(); ++it) {
                        if (!it->second.eligible) continue;
                        if (oldest == groups.end() || it->second.jobs.front().order < oldest->second.jobs.front().order)
                            oldest = it;
                    }
                    if (oldest == groups.end()) break;
                    auto& group = oldest->second;
                    auto& job = group.jobs.front();
                    double part = std::min(bytes, job.remaining);
                    job.remaining -= part; bytes -= part;
                    if (job.remaining <= epsilon) {
                        deliveries.emplace(cycle + 1 + latency, std::move(job.complete));
                        group.whole_bytes -= job.original_bytes;
                        group.jobs.pop_front();
                        if (group.jobs.empty()) groups.erase(oldest);
                    }
                }''' + s[end:]
s=s.replace('    struct Job { double remaining; Ready ready; Complete complete; bool eligible = false; };\n    std::vector<std::array<std::deque<Job>,2>> queues;', '''    struct Job { double remaining; int original_bytes; std::uint64_t order; Complete complete; };
    struct Group { Gate gate; std::deque<Job> jobs; std::uint64_t whole_bytes = 0; bool eligible = false; };
    std::uint64_t next_order = 0;
    std::vector<std::array<std::map<const Ready*, Group>,2>> queues;''')
assert s!=original
p.write_text(s)
p=repo/'include/memory.h'; original=p.read_text(); s=original
s=s.replace('    std::unique_ptr<SharedBandwidth> fabric;','''    std::unique_ptr<SharedBandwidth> fabric;
    SharedBandwidth::Gate fabric_receive_gate, fabric_write_gate;
    SharedBandwidth::Gate receive_gate() {
        if (!fabric_receive_gate) fabric_receive_gate = std::make_shared<const SharedBandwidth::Ready>(
            [this](int) { return can_receive_data(); });
        return fabric_receive_gate;
    }''')
s=s.replace('            read_cap, write_cap, l2_write_bandwidth_bytes_per_cycle, latency);','''            read_cap, write_cap, l2_write_bandwidth_bytes_per_cycle, latency);
        fabric_write_gate = std::make_shared<const SharedBandwidth::Ready>(
            [this](int) { return can_receive_data() && fabric_ready_writes.empty(); });''')
start=s.index('                    else fabric->enqueue(tx.endpoint, false, tx.bytes,')
end=s.index('\n                } else {',start)
s=s[:start]+'''                    else {
                        auto target = fills.find(tx.node_id);
                        auto gate = target == fills.end() ? SharedBandwidth::Gate{} : target->second.cache->receive_gate();
                        fabric->enqueue_gated(tx.endpoint, false, tx.bytes, std::move(gate),
                            [this,node_id](int) { retire_fabric_transaction(node_id); });
                    }''' + s[end:]
s=s.replace('''                fabric->enqueue(tx.endpoint, true, tx.bytes,
                    [this](int) { return can_receive_data() && fabric_ready_writes.empty(); },''','''                fabric->enqueue_gated(tx.endpoint, true, tx.bytes, fabric_write_gate,''')
assert 'fabric->enqueue_gated(tx.endpoint, true' in s
p.write_text(s)
diff=''
for name in ('memory.h','shared_bandwidth.h'):
    before=(r/'optimized-repo/include'/name).read_text()
    after=(repo/'include'/name).read_text()
    diff+=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='atomic-optimized/include/'+name,tofile='fabric-optimized/include/'+name))
(r/'fabric-optimization.diff').write_text(diff)
print('Prepared',repo)
