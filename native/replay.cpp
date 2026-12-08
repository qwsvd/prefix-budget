#include "cache.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
struct Row { std::int64_t time; std::size_t limit; prefix::Path path; };
struct Stats {
    std::vector<std::size_t> hits;
    std::vector<long long> latency;
    std::size_t evictions, peak, bytes;
    long long elapsed;
};

Stats replay(const std::vector<Row>& rows, std::size_t cap, std::int64_t delay, bool sample) {
    prefix::Cache cache(cap);
    Stats result{};
    result.hits.reserve(rows.size());
    result.latency.reserve(rows.size());
    std::size_t head = 0;
    auto publish = [&] {
        const auto& r = rows[head++];
        if (r.limit) cache.publish(r.path, r.limit);
    };
    const auto start = Clock::now();
    for (std::size_t i=0; i<rows.size(); ++i) {
        auto tick = sample ? Clock::now() : start;
        while (head<i && rows[head].time <= rows[i].time-delay) publish();
        result.hits.push_back(cache.lookup(rows[i].path)*512);
        if (sample) result.latency.push_back(std::chrono::duration_cast<Ns>(Clock::now()-tick).count());
    }
    while (head<rows.size()) publish();
    result.elapsed = std::chrono::duration_cast<Ns>(Clock::now()-start).count();
    result.evictions=cache.evictions;
    result.peak=cache.peak_blocks;
    result.bytes=cache.peak_bytes();
    return result;
}

template<class T> void array(const std::vector<T>& values) {
    std::cout << '[';
    for (std::size_t i=0;i<values.size();++i) std::cout << (i?",":"") << values[i];
    std::cout << ']';
}

int main() try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int count, configs, repeats;
    if (!(std::cin>>count>>configs>>repeats) || count<1 || configs<1 || repeats<1)
        throw std::runtime_error("invalid header");
    std::vector<Row> rows(count);
    std::int64_t last=0;
    for (auto& r:rows) {
        int n;
        if (!(std::cin>>r.time>>r.limit>>n) || r.time<last || n<0 || n>1000000 || r.limit>static_cast<std::size_t>(n))
            throw std::runtime_error("invalid request");
        last=r.time;
        r.path.resize(n);
        for (auto& key:r.path) if (!(std::cin>>key)) throw std::runtime_error("missing key");
    }
    while (configs--) {
        int cap;
        std::int64_t delay;
        if (!(std::cin>>cap>>delay) || cap<0 || delay<0) throw std::runtime_error("invalid config");
        auto r=replay(rows,cap,delay,true);
        std::sort(r.latency.begin(),r.latency.end());
        std::vector<long long> times;
        for (int i=0;i<repeats;++i) times.push_back(replay(rows,cap,delay,false).elapsed);
        std::cout<<"{\"evictions\":"<<r.evictions<<",\"peak_blocks\":"<<r.peak
                 <<",\"peak_bytes\":"<<r.bytes<<",\"p50_ns\":"<<r.latency[(count-1)/2]
                 <<",\"p99_ns\":"<<r.latency[(99ULL*count-1)/100]<<",\"elapsed_ns\":";
        array(times);
        std::cout<<",\"per_request\":";
        array(r.hits);
        std::cout<<"}\n";
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
