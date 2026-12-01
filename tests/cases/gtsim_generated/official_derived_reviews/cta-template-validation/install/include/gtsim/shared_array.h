#pragma once
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace GTSim {

template<class T> class ArrayPool;

// Read-only iteration makes sharing explicit. Builder mutations detach first;
// copying a node can never mutate another node's address or service descriptor.
template<class T> class SharedArray {
    friend class ArrayPool<T>;
    std::shared_ptr<std::vector<T>> values_;
    const std::vector<T>& values() const {
        static const std::vector<T> empty;
        return values_ ? *values_ : empty;
    }
public:
    SharedArray() = default;
    SharedArray(std::vector<T> values) { *this = std::move(values); }
    SharedArray& operator=(std::vector<T> values) {
        values_ = values.empty() ? nullptr : std::make_shared<std::vector<T>>(std::move(values));
        return *this;
    }
    void clear() { values_.reset(); }
    void push_back(const T& value) {
        if (!values_) values_ = std::make_shared<std::vector<T>>();
        else if (!values_.unique()) values_ = std::make_shared<std::vector<T>>(*values_);
        values_->push_back(value);
    }
    bool empty() const { return values().empty(); }
    std::size_t size() const { return values().size(); }
    const T& operator[](std::size_t i) const { return values()[i]; }
    const T& at(std::size_t i) const { return values().at(i); }
    auto begin() const { return values().begin(); }
    auto end() const { return values().end(); }
};

// Scope pools to a load/bind pass. Hash collisions are checked by full equality;
// the pool owns no payload after the pass, and nodes retain their own ownership.
template<class T> class ArrayPool {
    std::unordered_map<std::size_t, std::vector<std::weak_ptr<std::vector<T>>>> buckets_;
public:
    void intern(SharedArray<T>& array) {
        if (array.empty()) return;
        std::size_t hash = array.size();
        for (const T& value : array)
            hash ^= std::hash<T>{}(value) + std::size_t(0x9e3779b9) + (hash << 6) + (hash >> 2);
        auto& bucket = buckets_[hash];
        for (auto it = bucket.begin(); it != bucket.end();) {
            if (auto existing = it->lock()) {
                if (*existing == array.values()) { array.values_ = std::move(existing); return; }
                ++it;
            } else it = bucket.erase(it);
        }
        bucket.push_back(array.values_);
    }
    SharedArray<T> get(std::vector<T> values) {
        SharedArray<T> result(std::move(values));
        intern(result);
        return result;
    }
};
} // namespace GTSim
