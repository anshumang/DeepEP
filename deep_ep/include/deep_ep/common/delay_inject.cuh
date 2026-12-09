#pragma once

// DO NOT MERGE (testing only): random delay injection at the synchronization points of the unordered
// dispatch's done counters. Compiled in only when the JIT flags define EP_DELAY_INJECT_NS (the maximum delay of one
// site, ns), e.g. EP_JIT_EXTRA_FLAGS="-DEP_DELAY_INJECT_NS=20000 -DEP_DELAY_INJECT_SITES=0x3f".
//   EP_DELAY_INJECT_SITES  bit mask of the sites below (default: all)
//   EP_DELAY_INJECT_PCT    probability (percent) that one site visit sleeps (default 25)
//   EP_DELAY_BREAK         positive controls that must make the output check fail:
//                          1 = the epilogue does not wait on the done counters
//                          2 = the dispatch adds to the done counters before its stores complete
// Without EP_DELAY_INJECT_NS every helper is empty and the kernels compile as before.

#include <cstdint>

namespace deep_ep::delay_inject {

enum Site : int {
    kSenderStore = 0,      // dispatch sender, before its scale-out / local-bypass TMA stores
    kForwardStore = 1,     // dispatch forwarder, before its scale-up TMA store
    kExitStores = 2,       // dispatch exit, before the final TMA store commit / wait
    kDoneAdd = 3,          // dispatch exit, per (SM, peer) before the release add into the peer's done counter
    kLastSm = 4,           // dispatch exit, last SM, before the sender-counter reset and the done-target update
    kEpilogueRead = 5,     // copy epilogue, per warp before reading a token (slow reader)
    kEpilogueStart = 6,    // copy epilogue, before it reads the done target
};

#ifdef EP_DELAY_INJECT_NS
#ifndef EP_DELAY_INJECT_SITES
#define EP_DELAY_INJECT_SITES 0x7f
#endif
#ifndef EP_DELAY_INJECT_PCT
#define EP_DELAY_INJECT_PCT 25
#endif

__forceinline__ __device__ uint64_t globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

__forceinline__ __device__ uint32_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

// Sleeps a random time in [0, EP_DELAY_INJECT_NS) with probability EP_DELAY_INJECT_PCT; the seed mixes the site,
// the caller's indices and the global timer, so the pattern differs across calls, ranks and iterations
__forceinline__ __device__ void maybe_delay(const int& site, const int& a = 0, const int& b = 0) {
    if (not ((EP_DELAY_INJECT_SITES >> site) & 1))
        return;
    const uint64_t now = globaltimer();
    const uint32_t h = mix(now ^ (static_cast<uint64_t>(site) << 56) ^ (static_cast<uint64_t>(blockIdx.x) << 40) ^
                           (static_cast<uint64_t>(a) << 20) ^ static_cast<uint64_t>(b));
    if (h % 100 >= EP_DELAY_INJECT_PCT)
        return;
    const uint64_t deadline = now + (mix(h) % EP_DELAY_INJECT_NS);
    while (globaltimer() < deadline)
        __nanosleep(1000);
}
#else
__forceinline__ __device__ void maybe_delay(const int&, const int& = 0, const int& = 0) {}
#endif

#ifdef EP_DELAY_BREAK
constexpr int kBreak = EP_DELAY_BREAK;
#else
constexpr int kBreak = 0;
#endif

}  // namespace deep_ep::delay_inject
