#pragma once
#include <algorithm>
#include <cstdint>
#include <list>
#include <memory_resource>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace prefix {
using Key = std::uint64_t;
using Path = std::vector<Key>;

// Count requested container bytes, excluding allocator bookkeeping and trace data.
class Meter final : public std::pmr::memory_resource {
    std::pmr::memory_resource* upstream = std::pmr::new_delete_resource();
    void* do_allocate(std::size_t n, std::size_t align) override {
        void* p = upstream->allocate(n, align);
        current += n;
        peak = std::max(peak, current);
        return p;
    }
    void do_deallocate(void* p, std::size_t n, std::size_t align) override {
        current -= n;
        upstream->deallocate(p, n, align);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
public:
    std::size_t current = 0, peak = 0;
};

// Keys must already identify complete parent-qualified prefixes.
// Single writer. A method returns only after restoring ancestor recency order.
class Cache {
    using List = std::pmr::list<Key>;
    Meter meter;
    List order{&meter};
    struct Entry { List::iterator position; std::size_t readers; };
    std::pmr::unordered_map<Key, Entry> index{&meter};
    std::pmr::unordered_map<Key, std::pmr::vector<Key>> requests{&meter};
    std::size_t pinned = 0;
    const std::size_t capacity;
    void touch(Key key) {
        order.splice(order.end(), order, index.at(key).position);
    }
public:
    std::size_t evictions = 0, peak_blocks = 0;
    explicit Cache(std::size_t cap) : capacity(cap) { index.reserve(cap); }
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    std::size_t peak_bytes() const { return meter.peak; }
    Path resident() const { return Path(order.begin(), order.end()); }

    std::size_t lookup(const Path& path) {
        std::size_t n = 0;
        while (n < path.size() && index.count(path[n])) ++n;
        for (auto i = n; i; --i) touch(path[i-1]);
        return n;
    }

    // The owner must call release on both completion and cancellation.
    std::size_t acquire(Key request, const Path& path) {
        if (requests.count(request)) throw std::invalid_argument("duplicate request");
        const auto n = lookup(path);
        auto result = requests.try_emplace(request, path.begin(), path.begin()+n);
        for (Key key : result.first->second)
            if (index.at(key).readers++ == 0) ++pinned;
        return n;
    }

    bool release(Key request) {
        auto it = requests.find(request);
        if (it == requests.end()) return false;
        for (Key key : it->second)
            if (--index.at(key).readers == 0) --pinned;
        requests.erase(it);
        return true;
    }

    bool publish(const Path& path, std::size_t limit) {
        const auto n = std::min({capacity, limit, path.size()});
        std::size_t shared = 0;
        while (shared < n && index.count(path[shared])) ++shared;
        if (pinned) {
            auto outside = pinned;
            for (std::size_t i=0; i<shared; ++i)
                if (index.at(path[i]).readers) --outside;
            if (outside > capacity-n) return false;
        }
        // Protect the shared ancestors before freeing space. No transient overflow.
        for (auto i = shared; i; --i) touch(path[i-1]);
        auto victim = order.begin();
        while (order.size() > capacity - (n-shared)) {
            while (pinned && index.at(*victim).readers) ++victim;
            index.erase(*victim);
            victim = order.erase(victim);
            ++evictions;
        }
        for (auto i = n; i > shared; --i) {
            order.push_back(path[i-1]);
            index.emplace(path[i-1], Entry{std::prev(order.end()), 0});
        }
        for (auto i = shared; i; --i) touch(path[i-1]);
        peak_blocks = std::max(peak_blocks, order.size());
        return true;
    }
};
} // namespace prefix
