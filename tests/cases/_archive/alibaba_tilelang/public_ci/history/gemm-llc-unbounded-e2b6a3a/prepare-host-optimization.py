import pathlib,shutil,hashlib,json,difflib
base=pathlib.Path('/home/wch/work/ppu/gemm-speed-e2b6a3a')
r=pathlib.Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
repo=r/'optimized-repo'
assert not repo.exists()
shutil.copytree(base/'repo',repo)
p=repo/'include/memory.h';before=p.read_text()
manifest=json.loads((base/'html-material/source-manifest-e2b6a3a.json').read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['files']['include/memory.h']
start=before.index('    struct AtomicRequest {')
end=before.index('    struct Fill {',start)
section=r'''    using AtomicSpan = std::pair<std::int64_t, std::int64_t>;
    struct AtomicRequest {
        DAGNode* node;
        GlobalMemoryRequest request;
        int phase = 0, ready = 0;
        std::vector<AtomicSpan> locked;
    };
    std::map<int, AtomicRequest> atomics;
    // Accepted atomic ranges are mutually disjoint. Each overlap query needs
    // only the predecessor and successor in the corresponding matrix index.
    std::map<int, std::map<std::int64_t, std::int64_t>> atomic_ranges;
    std::multimap<int, int> atomic_write_deadlines;
    std::set<int> atomic_ready_writes;
    double atomic_service_ready = 0;

    static std::vector<AtomicSpan> atomic_spans(const GlobalMemoryRequest& request) {
        std::vector<AtomicSpan> spans;
        if (request.ranges.empty()) {
            if (request.bytes > 0)
                spans.emplace_back(request.key.line_addr, request.key.line_addr + request.bytes);
        } else {
            for (auto range : request.ranges)
                if (range.begin < range.end)
                    spans.emplace_back(request.key.line_addr + range.begin, request.key.line_addr + range.end);
        }
        std::sort(spans.begin(), spans.end());
        std::size_t used = 0;
        for (const auto span : spans) {
            if (used && span.first <= spans[used - 1].second)
                spans[used - 1].second = std::max(spans[used - 1].second, span.second);
            else spans[used++] = span;
        }
        spans.resize(used);
        return spans;
    }

    Admission enqueue_atomic(DAGNode& node, const GlobalMemoryRequest& request) {
        if (downstream) throw std::invalid_argument("atomic RMW must be arbitrated at the shared LLC");
        if (atomics.size() >= static_cast<size_t>(inflight_limit)) return Admission::AtomicSlotsFull;
        auto admission = transaction_admission();
        if (admission != Admission::Accepted) return admission;
        auto spans = atomic_spans(request);
        auto matrix = atomic_ranges.find(request.key.matrix_id);
        if (matrix != atomic_ranges.end()) {
            const auto& index = matrix->second;
            for (const auto& span : spans) {
                auto next = index.lower_bound(span.first);
                if (next != index.end() && next->first < span.second) return Admission::AddressConflict;
                if (next != index.begin() && std::prev(next)->second > span.first) return Admission::AddressConflict;
            }
        }
        int token = next_fill_token--;
        if (!enqueue_transaction_key(token, request.key, false, request.bytes, false, request.ranges,
                                     false, fabric ? node.sm_id / source_cus_per_endpoint : endpoint))
            throw std::logic_error("atomic admission changed without intervening service");
        for (const auto& span : spans)
            atomic_ranges[request.key.matrix_id].emplace(span.first, span.second);
        atomics.emplace(token, AtomicRequest{&node, request, 0, 0, std::move(spans)});
        node.global_request_bytes += request.bytes;
        return Admission::Accepted;
    }

    void progress_atomics(std::vector<int>& completed, int cycle) {
        std::vector<int> result;
        for (int token : completed) {
            auto found = atomics.find(token);
            if (found == atomics.end()) { result.push_back(token); continue; }
            auto& state = found->second;
            if (state.phase == 0) {
                int elements = state.request.bytes / state.node->element_size_bytes();
                int rate = state.node->atomic_elements_per_cycle;
                atomic_service_ready = std::max(double(cycle), atomic_service_ready) + double(elements) / rate;
                state.ready = static_cast<int>(std::ceil(atomic_service_ready)) + state.node->atomic_tail_cycles;
                state.phase = 1;
                atomic_write_deadlines.emplace(state.ready, token);
            } else if (state.phase == 2) {
                result.push_back(state.node->id);
                auto matrix = atomic_ranges.find(state.request.key.matrix_id);
                if (matrix != atomic_ranges.end()) {
                    for (const auto& span : state.locked) matrix->second.erase(span.first);
                    if (matrix->second.empty()) atomic_ranges.erase(matrix);
                }
                atomics.erase(found);
            } else throw std::logic_error("unexpected atomic completion phase");
        }
        completed.swap(result);
        while (!atomic_write_deadlines.empty() && atomic_write_deadlines.begin()->first <= cycle) {
            atomic_ready_writes.insert(atomic_write_deadlines.begin()->second);
            atomic_write_deadlines.erase(atomic_write_deadlines.begin());
        }
        // Preserve the original ascending token order among all due writes.
        // No cache service occurs within this phase; capacity cannot recover
        // after a rejection until a later step.
        for (auto it = atomic_ready_writes.begin(); it != atomic_ready_writes.end();) {
            int token = *it;
            auto& state = atomics.at(token);
            const auto& request = state.request;
            if (!enqueue_transaction_key(token, request.key, true, request.bytes, false, request.ranges, false,
                                         fabric ? state.node->sm_id / source_cus_per_endpoint : endpoint)) break;
            state.phase = 2;
            state.node->global_request_bytes += request.bytes;
            it = atomic_ready_writes.erase(it);
        }
    }

'''
after=before[:start]+section+before[end:]
after=after.replace('#include <optional>','#include <optional>\n#include <set>')
p.write_text(after)
(r/'host-optimization.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='e2b6a3a/include/memory.h',tofile='experimental/include/memory.h')))
(r/'host-optimization.json').write_text(json.dumps({'base_commit':manifest['commit'],'modified_files':['include/memory.h'],'before_sha256':hashlib.sha256(before.encode()).hexdigest(),'after_sha256':hashlib.sha256(after.encode()).hexdigest(),'changes':['Index disjoint active atomic byte ranges by matrix and start address.','Track due atomic writes by deadline and retain ascending token admission order.'],'hardware_parameters_changed':False},indent=2))
print('Prepared isolated host optimization:',repo)
