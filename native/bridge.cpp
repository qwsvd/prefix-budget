#include "cache.hpp"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace prefix;
API Cache* pb_create(std::size_t capacity) noexcept {
    try { return new Cache(capacity); } catch (...) { return nullptr; }
}
API void pb_destroy(Cache* cache) noexcept { delete cache; }
API long long pb_acquire(Cache* cache, Key id, const Key* keys, std::size_t n) noexcept {
    try { return static_cast<long long>(cache->acquire(id,Path(keys,keys+n))); }
    catch (...) { return -1; }
}
API int pb_release(Cache* cache, Key id) noexcept {
    try { return cache->release(id); } catch (...) { return -1; }
}
API long long pb_publish(Cache* cache,const Key* keys,std::size_t n,Key* output,std::size_t capacity) noexcept {
    try {
        if (!cache->publish(Path(keys,keys+n),n)) return -2;
        auto live=cache->resident();
        if (live.size()>capacity) return -1;
        std::copy(live.begin(),live.end(),output);
        return static_cast<long long>(live.size());
    } catch (...) { return -1; }
}
