#include "cache.hpp"
#include <stdexcept>

void require(bool ok) {
    if (!ok) throw std::runtime_error("cache lifecycle invariant failed");
}

int main() {
    prefix::Cache c(3);
    require(c.publish({1,2,3},3));
    require(c.acquire(100,{1,2,4})==2);
    require(c.acquire(101,{1,2,3})==3);
    bool duplicate=false;
    try { c.acquire(101,{1}); }
    catch (const std::invalid_argument&) { duplicate=true; }
    require(duplicate);
    require(!c.publish({1,2,4},3));
    require(c.evictions==0 && c.lookup({1,2,3})==3);
    require(c.release(101) && !c.release(101));
    require(c.publish({1,2,4},3));
    require(!c.publish({5,6},2));
    require(c.release(100));
    require(c.publish({5,6},2));
    require(c.lookup({5,6})==2);
    require(c.acquire(102,{5})==1);
    require(c.lookup({1})==1);
    require(c.publish({7,8},2));
    require(c.lookup({5})==1 && c.lookup({7,8})==2);
    require(c.release(102));
    require(c.peak_blocks==3);
}
