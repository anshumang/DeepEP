#pragma once

// MIT License
//
// Copyright (c) 2025 DeepSeek
// Changes and additions copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <deep_ep/common/comm_unordered.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/diag_gin.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/gin_resource_alloc_unordered.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/layout_unordered.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/combine_utils.cuh>


namespace deep_ep::elastic {

// In-band header in the first slot of a scale-out chunk: written bit, token count, more chunks follow
static constexpr int64_t kScaleoutHeaderWrittenBit = static_cast<int64_t>(1) << 63;

__device__ __forceinline__ int64_t pack_scaleout_header(const int& count, const bool& more) {
    return kScaleoutHeaderWrittenBit | (static_cast<int64_t>(count) << 1) | static_cast<int64_t>(more);
}

__device__ __forceinline__ bool unpack_scaleout_header(const int64_t& header, int& count, bool& more) {
    count = static_cast<int>((header >> 1) & 0x3fffffff);
    more = (header & 1) != 0;
    return header < 0;
}

// The tokens of one (channel, scale-out peer) pair travel in chunks at fixed slots: a small first
// chunk, so the peer starts forwarding early, then chunks of a quarter of the channel, or of an
// eighth with 4 signals per channel (two chunks per signal: a wide channel, few SMs). One put per
// chunk; the chunk holding the last token carries `more = false` (it may hold no token at all).
template <int kNumMaxTokensPerChannel, int kNumSignalsPerChannel>
struct DispatchChunks {
    static constexpr int kNumBody = 2 * kNumSignalsPerChannel > 4 ? 2 * kNumSignalsPerChannel : 4;
    static constexpr int kSize = math::constexpr_ceil_div(kNumMaxTokensPerChannel, kNumBody) > 4 ?
                                 math::constexpr_ceil_div(kNumMaxTokensPerChannel, kNumBody) : 4;
    static constexpr int kFirst = kSize / 3 > 1 ? kSize / 3 : 1;
    __device__ __forceinline__ static constexpr int start(const int& j) {
        return j == 0 ? 0 : kFirst + (j - 1) * kSize;
    }
    __device__ __forceinline__ static constexpr int index(const int& slot) {
        return slot < kFirst ? 0 : 1 + (slot - kFirst) / kSize;
    }
    // Every chunk index a stream can use; the header-only last chunk may start at slot `kNumMaxTokensPerChannel`
    static constexpr int kNum = 1 + (kNumMaxTokensPerChannel < kFirst ? 0 : 1 + (kNumMaxTokensPerChannel - kFirst) / kSize);
};

template <bool kDoCPUSync,
          bool kReuseSlotIndices,
          bool kAllowMultipleReduction,
          bool kDoExpand,
          int kNumSMs,
          int kNumNotifyWarps, int kNumChannelsPerSM,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kNumGinSignals,
          int kDebugChecks,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32),
          int kNumChannels = kNumChannelsPerSM * kNumSMs,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          int kNumSlotsPerChannel = kNumMaxTokensPerChannel + 1,
          // Signals of a channel: chunk `j` signals `j % kNumSignalsPerChannel`
          int kNumSignalsPerChannel = gin_alloc::constexpr_num_parts(kNumGinSignals, kNumSMs, kNumQPs, true, kNumChannelsPerSM),
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumNotifyThreads = kNumNotifyWarps * 32,
          int kNumThreads = kNumNotifyThreads + kNumChannelsPerSM * 64>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_unordered_dispatch_impl(
    void* x, sf_pack_t* sf, topk_idx_t* topk_idx, float* topk_weights,
    topk_idx_t* copied_topk_idx,
    int* cumulative_local_expert_recv_stats,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    int* num_unaligned_recv_tokens_per_expert,
    int* dst_buffer_slot_idx,
    int* token_metadata_at_forward,
    int* token_map_at_dispatch,
    const int num_tokens,
    const int sf_token_stride, const int sf_hidden_stride,
    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
    void* buffer,
    void* workspace, void* mapped_host_workspace,
    const int scaleout_rank_idx, const int scaleup_rank_idx) {
    using chunks = DispatchChunks<kNumMaxTokensPerChannel, kNumSignalsPerChannel>;
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    EP_STATIC_ASSERT(kNumExperts % kNumScaleupRanks == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");
    EP_STATIC_ASSERT(kNumScaleoutRanks <= 32 and kNumTopk <= 32, "One lane per scale-out peer and per top-k selection");
    EP_STATIC_ASSERT(chunks::kNum <= 32, "Too many chunks per stream");
    EP_STATIC_ASSERT(gin_alloc::constexpr_channels_per_sm(kNumGinSignals, kNumSMs, kNumQPs, true, kNumChannelsPerSM)
                         == kNumChannelsPerSM, "GIN signal budget cannot host the launched channel count");

    // Utils
    // NOTES: channel `sm_idx * kNumChannelsPerSM + i` is served by send warp `i` and forward warp `i` of the SM
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
    const bool is_notify_warp = warp_idx < kNumNotifyWarps;
    const bool is_forward_warp = warp_idx >= kNumNotifyWarps + kNumChannelsPerSM;
    const int channel_in_sm = (warp_idx - kNumNotifyWarps) % kNumChannelsPerSM;
    const int channel_idx = sm_idx * kNumChannelsPerSM + channel_in_sm;

    // Workspaces
    const auto workspace_layout = layout::WorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
    const auto host_workspace_layout = layout::WorkspaceLayout(mapped_host_workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // Shared memory: the notify counters, then one TMA token buffer per send and per forward warp
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0 ?
        math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * sizeof(int) : 0;
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % ptx::kNumTMAAlignBytes == 0, "Invalid TMA alignment");
    constexpr int kNotifyBarrierIndex = 1;

    // NCCL Gin handle: the channel's QP, and the channel's signals on it
    const auto [qp_idx, sharing_mode] = comm::unordered::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM, true>(
        sm_idx, channel_in_sm, is_notify_warp);
    const auto gin = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);
    const auto signal_id = [&](const int& chunk_idx) {
        return static_cast<ncclGinSignal_t>(comm::unordered::get_qp_signal_id<kNumSMs, kNumQPs, kNumChannelsPerSM, true>(
            sm_idx, channel_in_sm) * kNumSignalsPerChannel + chunk_idx % kNumSignalsPerChannel);
    };

    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto scaleout_token_layout = layout::TokenLayoutUnordered(
        kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto tma_buffer = layout::BufferLayout<true>(
        token_layout, 2 * kNumChannelsPerSM, 1, math::advance_ptr<int>(smem, kNumSmemBytesForNotify))
        .get_rank_buffer(is_notify_warp ? 0 : warp_idx - kNumNotifyWarps).get_token_buffer(0);

    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
    auto scaleout_send_buffer = layout::BufferLayoutUnordered<false>(
        scaleout_token_layout, kNumScaleoutRanks, kNumChannels * kNumSlotsPerChannel, scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_recv_buffer = layout::BufferLayoutUnordered<false>(
        scaleout_token_layout, kNumScaleoutRanks, kNumChannels * kNumSlotsPerChannel, scaleout_send_buffer.get_buffer_end_ptr());
    const auto get_header_ptr = [&](const layout::BufferLayoutUnordered<false>& buffer_layout,
                                    const int& peer_idx, const int& chunk_idx) {
        return buffer_layout.get_rank_buffer(peer_idx).get_channel_buffer<kNumSlotsPerChannel>(channel_idx)
            .get_token_buffer(chunks::start(chunk_idx)).get_hdr_ptr();
    };

    // Flush the previous kernel's puts before this kernel writes `buffer`. Flush all the contexts, as
    // the previous kernel can use a different QP count. SM 0 does not flush, as in the hybrid barrier:
    // it runs the scale-up leg, and a flush on it delays that leg.
    if (sm_idx > 0)
        comm::unordered::flush_gin_contexts<(kNumSMs - 1) * (kNumThreads / 32), kNumTimeoutCycles>(
            nccl_dev_comm, nccl_dev_comm.ginContextCount, (sm_idx - 1) * (kNumThreads / 32) + warp_idx);
    cooperative_groups::this_grid().sync();

    // Zero the chunk headers of the remote peers before the entry barrier: the header words hold
    // whatever the kernels between two dispatches wrote, and no peer puts before the barrier
    if (is_forward_warp and lane_idx < kNumScaleoutRanks and lane_idx != scaleout_rank_idx) {
        #pragma unroll
        for (int j = 0; j < chunks::kNum; ++ j)
            *get_header_ptr(scaleout_recv_buffer, lane_idx, j) = 0;
        ptx::fence_release_sys();
    }

    // Debug check: the GIN signals must be in the expected state before the entry barrier
    if constexpr (kDebugChecks & kDebugCheckTokenSync)
        diag::check_gin_signals(nccl_dev_comm, sm_idx * kNumThreads + thread_idx, kNumSMs * kNumThreads);

    comm::unordered::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                                 kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag0, false, true, true>(
        gin, workspace_layout, scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // Init TMA for send and forward warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (not is_notify_warp and ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    if (is_notify_warp) {
        // Count tokens per rank and per expert, reduce over the grid, exchange with the scale-out
        // and scale-up peers, and write the prefix sums the epilogue uses
        constexpr int kNumAlignedElems = kNumSmemBytesForNotify / sizeof(int);
        const auto rank_expert_count = math::advance_ptr<int>(smem, 0);
        int *rank_count = rank_expert_count, *expert_count = rank_expert_count + kNumRanks;
        #pragma unroll
        for (int i = 0; i < kNumAlignedElems / kNumNotifyThreads; ++ i)
            rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Atomic add on shared memory
        const auto global_warp_idx = sm_idx * kNumNotifyWarps + warp_idx;
        for (int i = global_warp_idx; i < num_tokens; i += kNumNotifyWarps * kNumSMs) {
            const auto dst_expert_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
            if (dst_expert_idx >= 0)
                atomicAdd_block(expert_count + dst_expert_idx, 1);
            const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                atomicAdd_block(rank_count + dst_rank_idx, 1);
        }
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Full-grid reduction
        #pragma unroll
        for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
            const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
            ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
        }

        if (sm_idx == 0) {
            // Wait all SMs' arrival
            #pragma unroll
            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumSMs) {
                        workspace_layout.get_scaleout_rank_expert_count_ptr<true>()[i] =
                            math::encode_decode_positive<int>(status & 0xffffffffll);
                        workspace_layout.get_notify_reduction_workspace_ptr()[i] = 0;
                        return true;
                    }
                    if (is_last_check) {
                        printf("DeepEP hybrid notify (GPU reduction) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "thread: %d, status: %d | %d, expected: %d\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumSMs);
                    }
                    return false;
                });
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Issue scale-out writes to peers
            EP_STATIC_ASSERT(kReuseSlotIndices or kNumScaleoutRanks <= kNumNotifyThreads,
                             "kNumScaleoutRanks must be less than kNumNotifyThreads");
            if (thread_idx < kNumScaleoutRanks) {
                const auto dst_scaleout_rank_idx = thread_idx;
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_rank_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumScaleupRanks * sizeof(int), dst_scaleout_rank_idx,
                    ncclGinOptFlagsAggregateRequests);
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_expert_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumExpertsPerScaleout * sizeof(int), dst_scaleout_rank_idx);
            }
            __syncwarp();

            // NOTES: RDMA operations have a minimum write granularity of 1024 bytes, so an integer write is atomic
            const auto recv_and_reduce = [=](const auto& get_ptr_func, const bool& is_expert_reduction = false) -> int {
                int count = 0;
                #pragma unroll
                for (int j = 0; j < kNumScaleoutRanks; ++ j) {
                    const auto ptr = get_ptr_func(j);
                    int decoded;
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check){
                        decoded = math::encode_decode_positive(ptx::ld_acquire_sys<int>(ptr));
                        if (math::is_decoded_positive_ready(decoded))
                            return true;
                        if (is_last_check) {
                            printf("DeepEP hybrid notify (scale-out %s reduction) timeout, scale-out: %d, scale-up: %d, "
                                   "thread: %d, wait scale-out: %d, decoded: %d\n",
                                   is_expert_reduction ? "expert" : "rank",
                                   scaleout_rank_idx, scaleup_rank_idx, thread_idx, j, decoded);
                            comm::unordered::report_gin_queue(gin.gin, scaleout_rank_idx, scaleup_rank_idx);
                        }
                        return false;
                    });
                    count += decoded, *ptr = 0;
                }
                return count;
            };

            // Write into all scale-up peers' rank-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumScaleupRanks; i += kNumNotifyThreads) {
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_peer_idx, i);
                });
                const int64_t counter = (static_cast<int64_t>(kNumScaleupRanks) << 32ll) | count;
                gin.put_value<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_rank_count_ptr<false>() + scaleup_rank_idx, counter, i);
            }
            __syncwarp();

            // Atomic add into all scale-up peers' expert-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumExpertsPerScaleout; i += kNumNotifyThreads) {
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_peer_idx, i);
                }, true);
                const int64_t counter = (1ll << 32ll) | count;
                gin.red_add_rel<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_expert_count_ptr<false>() + i % kNumExpertsPerRank,
                    counter, i / kNumExpertsPerRank);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // From now on, the `rank` and `expert` sizes are the local ones
            expert_count = rank_expert_count + kNumScaleupRanks;

            // Wait for the local counters
            EP_STATIC_ASSERT(kNumNotifyWarps == 0 or kNumScaleupRanks + kNumExpertsPerRank <= kNumNotifyWarps * 32,
                             "Insufficient notify threads");
            comm::timeout_while<kNumTimeoutCycles>(thread_idx < kNumScaleupRanks + kNumExpertsPerRank,
                [&](const bool& is_last_check) {
                const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + thread_idx);
                if ((status >> 32ull) == kNumScaleupRanks) {
                    const auto count = static_cast<int>(status & 0xffffffffll);
                    const auto aligned_count = math::align<int>(count, thread_idx < kNumScaleupRanks ? 1 : kExpertAlignment);
                    workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] = 0;
                    if constexpr (kDoCPUSync) {
                        host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] =
                            math::encode_decode_positive(aligned_count);
                    }
                    if (cumulative_local_expert_recv_stats != nullptr and thread_idx >= kNumScaleupRanks)
                        atomicAdd(cumulative_local_expert_recv_stats + (thread_idx - kNumScaleupRanks), count);
                    if (num_unaligned_recv_tokens_per_expert != nullptr and thread_idx >= kNumScaleupRanks)
                        num_unaligned_recv_tokens_per_expert[thread_idx - kNumScaleupRanks] = count;
                    rank_expert_count[thread_idx] = aligned_count;
                    return true;
                }
                if (is_last_check) {
                    printf("DeepEP hybrid notify (scale-up reduction) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                           "thread: %d, status: %d | %d, expected: %d\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                           static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumScaleupRanks);
                }
                return false;
            });
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Prefix sums by the warps of the first SM
            const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                int psum = 0;
                #pragma unroll
                for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++ i) {
                    const auto idx = i * 32 + lane_idx;
                    const auto mem_idx = idx - is_exclusive;
                    const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                    const auto sum = psum + ptx::warp_inclusive_sum(value, lane_idx);
                    if (idx < n + is_exclusive)
                        out[idx] = sum;
                    psum = ptx::exchange(sum, 31);
                }
            };
            if (warp_idx == 0) {
                do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumScaleupRanks, 0);
            } else if (warp_idx == 1) {
                do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
            }
        }
    } else if (not is_forward_warp) {
        // Send warp: copy each token of the channel into a slot per destination scale-out rank, and put a
        // peer's chunk once it is full. Lane `i` owns the stream to scale-out rank `i`; the local rank's
        // slots are the receive buffer itself, published to the forward warp through a workspace tail.
        const auto local_recv_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx)
            .get_channel_buffer<kNumSlotsPerChannel>(channel_idx);
        int stored_scaleout_tail = 0, stored_chunk_idx = 0;
        int stored_combine_slot_tail = 0;
        const auto flush_chunk = [&](const bool& is_final) {
            if (lane_idx == scaleout_rank_idx) {
                // NOTES: the TMA stores into the slots completed before the release
                ptx::st_release_sys(workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx),
                                    math::pack2<int, int64_t>(is_final, stored_scaleout_tail));
            } else if (lane_idx < kNumScaleoutRanks) {
                const int slot_idx = chunks::start(stored_chunk_idx);
                const int count = stored_scaleout_tail - slot_idx;
                auto send_token = scaleout_send_buffer.get_rank_buffer(lane_idx)
                    .get_channel_buffer<kNumSlotsPerChannel>(channel_idx).get_token_buffer(slot_idx);
                *send_token.get_hdr_ptr() = pack_scaleout_header(count, not is_final);
                ptx::fence_acq_rel_sys();
                gin.put<ncclTeamTagRail>(
                    local_recv_buffer.get_token_buffer(slot_idx).get_base_ptr(), send_token.get_base_ptr(),
                    scaleout_token_layout.get_num_bytes<false>() * (count > 0 ? count : 1), lane_idx, 0,
                    ncclGin_SignalAdd{signal_id(stored_chunk_idx), 1ull});
            }
            stored_chunk_idx += 1;
        };

        // Preload next token
        const auto preload_next_token = [&](const int& token_idx) {
            if (token_idx >= num_tokens)
                return;
            const auto token_i64_idx = static_cast<int64_t>(token_idx);
            if (ptx::elect_one_sync()) {
                ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
                                 mbarrier_ptr, kNumHiddenBytes);
            }
            __syncwarp();
            if constexpr (kNumSFPacks > 0) {
                EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
                const auto gmem_src_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                const auto smem_dst_ptr = tma_buffer.get_sf_ptr();
                #pragma unroll
                for (int k = lane_idx; k < kNumSFPacks; k += 32)
                    ptx::cp_async_ca(gmem_src_ptr + k * sf_hidden_stride, smem_dst_ptr + k);
                ptx::cp_async_mbarrier_arrive(mbarrier_ptr);
                __syncwarp();
            }
        };

        // Iterate all tokens
        preload_next_token(channel_idx);
        for (int token_idx = channel_idx; token_idx < num_tokens; token_idx += kNumChannels) {
            // Load top-k indices and weights
            int stored_dst_scaleout_rank_idx = -1, stored_dst_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto uncasted_dst_expert_idx = __ldg(topk_idx + token_idx * kNumTopk + lane_idx);
                const auto dst_expert_idx = static_cast<int>(uncasted_dst_expert_idx);
                stored_dst_scaleout_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerScaleout : -1;
                stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                if (topk_weights != nullptr)
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
                if (copied_topk_idx != nullptr)
                    copied_topk_idx[token_idx * kNumTopk + lane_idx] = uncasted_dst_expert_idx;
            }
            __syncwarp();

            // Add source metadata (rank index and token index)
            if (ptx::elect_one_sync())
                *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
            ptx::tma_store_fence();
            __syncwarp();

            // Deduplicate ranks and assign slots
            int stored_dst_slot_idx = -1;
            const auto stored_old_slot_idx = ptx::exchange(
                stored_scaleout_tail, stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
            if (ptx::deduplicate(stored_dst_scaleout_rank_idx, lane_idx) and stored_dst_scaleout_rank_idx >= 0)
                stored_dst_slot_idx = stored_old_slot_idx;
            const auto scaleout_rank_mask = ptx::reduce_or(stored_dst_scaleout_rank_idx >= 0 ? (1u << stored_dst_scaleout_rank_idx) : 0u);
            stored_scaleout_tail += (scaleout_rank_mask >> lane_idx) & 1;

            // Map for the combine: where each selection's partial comes back, `pack(scale-out rank, slot, channel)`.
            // With multiple reduction, the selections of one scale-out rank share the token's slot; in the expand
            // mode every valid selection has its own slot; otherwise one slot per destination global rank.
            if constexpr (not kReuseSlotIndices) {
                int combine_slot;
                const int combine_slot_base = ptx::exchange(
                    stored_combine_slot_tail, stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
                if constexpr (kAllowMultipleReduction) {
                    combine_slot = combine_slot_base;
                } else if constexpr (kDoExpand) {
                    const uint32_t below_mask = ptx::match(stored_dst_scaleout_rank_idx) & ((1u << lane_idx) - 1u);
                    combine_slot = combine_slot_base + __popc(below_mask);
                } else {
                    const uint32_t master_mask = ptx::gather(
                        ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0);
                    const uint32_t same_scaleout_mask = ptx::match(stored_dst_scaleout_rank_idx);
                    const int master_lane_idx = ptx::get_master_lane_idx(ptx::match(stored_dst_rank_idx));
                    combine_slot = combine_slot_base + __popc(master_mask & same_scaleout_mask & ((1u << master_lane_idx) - 1u));
                }
                if (lane_idx < kNumTopk) {
                    token_map_at_dispatch[token_idx * kNumTopk + lane_idx] = stored_dst_scaleout_rank_idx >= 0 ?
                        pack_combine_recv_addr(stored_dst_scaleout_rank_idx, combine_slot, channel_idx) : -1;
                }
                __syncwarp();

                if constexpr (kAllowMultipleReduction) {
                    stored_combine_slot_tail += (scaleout_rank_mask >> lane_idx) & 1;
                } else {
                    const uint32_t counted_mask = kDoExpand ? 0xffffffffu : ptx::gather(ptx::deduplicate(stored_dst_rank_idx, lane_idx));
                    int my_targeted_count = 0;
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        const int dst_k = __shfl_sync(0xffffffff, stored_dst_scaleout_rank_idx, k);
                        my_targeted_count += (dst_k == lane_idx and ((counted_mask >> k) & 1u)) ? 1 : 0;
                    }
                    stored_combine_slot_tail += my_targeted_count;
                }
            }

            // Wait for the token, and store it into the send (or the local receive) slots
            if (ptx::elect_one_sync()) {
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
            }
            __syncwarp();
            if (stored_dst_slot_idx >= 0) {
                const auto dst_buffer = stored_dst_scaleout_rank_idx == scaleout_rank_idx ?
                    local_recv_buffer :
                    scaleout_send_buffer.get_rank_buffer(stored_dst_scaleout_rank_idx).get_channel_buffer<kNumSlotsPerChannel>(channel_idx);
                ptx::tma_store_1d(dst_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                  tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            }
            ptx::tma_store_commit();
            ptx::tma_store_wait();
            __syncwarp();

            // Preload the next token (overlapping with the puts)
            preload_next_token(token_idx + kNumChannels);

            // Flush every stream whose chunk is full
            if (stored_scaleout_tail == chunks::start(stored_chunk_idx + 1))
                flush_chunk(false);
            __syncwarp();
        }

        // The last chunk of every stream
        flush_chunk(true);
        __syncwarp();
    } else {
        // Forward warp: lane `i` tracks the stream from scale-out rank `i`, the warp forwards the
        // arrived tokens of one peer at a time to the scale-up peers over NVLink
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumSlotsPerChannel>(channel_idx);
        scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Lane `k` keeps the shadow of signal `k` of the channel
        const uint64_t signal_base = lane_idx < kNumSignalsPerChannel ? *gin.gin.getSignalShadowPtr(signal_id(lane_idx)) : 0;

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Shape of `dst_buffer_slot_idx`: `[kNumChannels, kNumScaleoutRanks, kNumMaxTokensPerChannel, kNumTopk]`
        dst_buffer_slot_idx += channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel * kNumTopk);

        // Linked list index: `[kNumChannels, kTop + 1, kNumScaleupRanks]`. The forward list and the linked lists
        // hold two FIFOs each, remote tokens from entry 0 up and local ones from `kTop` down, so that the
        // combine replays the remote tokens first (see `pack_forward_fifo_tails`)
        constexpr int kTop = kNumScaleoutRanks * kNumMaxTokensPerChannel;
        const auto fifo_idx = [=](const bool& is_local, const int& n) { return is_local ? kTop - n : n; };
        const auto transform_linked_list_idx = [=](const int& idx) {
            return channel_idx * ((kTop + 1) * kNumScaleupRanks) + idx * kNumScaleupRanks + scaleup_rank_idx;
        };

        // Per-lane stream state: arrived slots, forwarded slots, finished, next chunk
        const bool is_remote_src = lane_idx < kNumScaleoutRanks and lane_idx != scaleout_rank_idx;
        int stored_tail = 0, stored_old_tail = 0, stored_next_chunk = 0;
        bool stored_finished = lane_idx >= kNumScaleoutRanks;
        int num_signal_puts = 0;   // Lane `k`: puts that landed on signal `k` (valid once all streams finished)

        // Refresh all streams. A chunk landed when its header is visible and every visible chunk header of its
        // signal is matched by a landed put: a put signals only after all its bytes landed, so the
        // visible headers can only outnumber the landed puts.
        const auto refresh = [&]() {
            const int landed = lane_idx < kNumSignalsPerChannel ? static_cast<int>(comm::unordered::signal_delta(
                gin.gin.readSignal(signal_id(lane_idx), comm::unordered::kNumSignalBits, cuda::memory_order_acquire), signal_base)) : 0;
            int counts[chunks::kNum];
            bool mores[chunks::kNum], visible[chunks::kNum];
            int num_visible[kNumSignalsPerChannel] = {};
            #pragma unroll
            for (int j = 0; j < chunks::kNum; ++ j) {
                visible[j] = is_remote_src and unpack_scaleout_header(
                    ptx::ld_acquire_sys<int64_t>(scaleout_recv_buffer.get_rank_buffer(lane_idx)
                        .get_token_buffer(chunks::start(j)).get_hdr_ptr()), counts[j], mores[j]);
                num_visible[j % kNumSignalsPerChannel] += visible[j];
            }
            bool complete[kNumSignalsPerChannel];
            #pragma unroll
            for (int k = 0; k < kNumSignalsPerChannel; ++ k) {
                num_visible[k] = ptx::reduce_add(num_visible[k]);
                complete[k] = num_visible[k] == ptx::exchange(landed, k);
                num_signal_puts = lane_idx == k ? num_visible[k] : num_signal_puts;
            }
            if (is_remote_src) {
                bool alive = true;
                #pragma unroll
                for (int j = 0; j < chunks::kNum; ++ j) {
                    if (j < stored_next_chunk)
                        continue;
                    alive &= visible[j] and complete[j % kNumSignalsPerChannel];
                    if (alive) {
                        stored_tail = chunks::start(j) + counts[j];
                        stored_next_chunk = j + 1;
                        stored_finished = not mores[j];
                    }
                }
            } else if (lane_idx == scaleout_rank_idx) {
                int finished;
                math::unpack2<int, int64_t>(ptx::ld_acquire_sys<int64_t>(
                    workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx)), finished, stored_tail);
                stored_finished = finished;
            }
            __syncwarp();
        };

        // Forward tokens from scale-out ranks
        int num_remote_processed = 0, num_local_processed = 0;
        int stored_remote_counters[kNumScaleupRanksPerLane] = {}, stored_local_counters[kNumScaleupRanksPerLane] = {};
        int recv_scaleout_rank_idx = channel_idx % kNumScaleoutRanks;
        uint32_t wip_mask;
        while ((wip_mask = ptx::gather(stored_tail > stored_old_tail or not stored_finished))) {
            // Pick the next unfinished rank in round-robin and wait for its tokens. Taking turns, rather than
            // whichever rank is ready, keeps the local tokens from running ahead of the remote ones in the
            // forward list, which the combine replays in order.
            const auto offset = (recv_scaleout_rank_idx + 1) % kNumScaleoutRanks;
            const auto hi_mask = (wip_mask >> offset) << offset;
            recv_scaleout_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                if (ptx::exchange(static_cast<int>(stored_tail > stored_old_tail or stored_finished), recv_scaleout_rank_idx))
                    return true;
                refresh();
                if (is_last_check and lane_idx < kNumScaleoutRanks) {
                    printf("DeepEP hybrid dispatch (forwarding) timeout, scale-out: %d, scale-up: %d, channel: %d, "
                           "lane: %d, forwarded: %d, arrived: %d, finished: %d, next chunk: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, channel_idx, lane_idx,
                           stored_old_tail, stored_tail, static_cast<int>(stored_finished), stored_next_chunk);
                    comm::unordered::report_gin_queue(gin.gin, scaleout_rank_idx, scaleup_rank_idx);
                }
                return false;
            });

            // Process up to 16 slots of the rank
            const auto start_slot_idx = ptx::exchange(stored_old_tail, recv_scaleout_rank_idx);
            const auto end_slot_idx = std::min(ptx::exchange(stored_tail, recv_scaleout_rank_idx), start_slot_idx + 16);
            if (lane_idx == recv_scaleout_rank_idx)
                stored_old_tail = end_slot_idx;
            const auto recv_buffer = scaleout_recv_buffer.get_rank_buffer(recv_scaleout_rank_idx);
            const bool is_local = recv_scaleout_rank_idx == scaleout_rank_idx;
            for (int slot_idx = start_slot_idx; slot_idx < end_slot_idx; ++ slot_idx) {
                // Load the token
                ptx::tma_store_wait();
                __syncwarp();
                if (ptx::elect_one_sync()) {
                    ptx::tma_load_1d(tma_buffer.get_base_ptr(), recv_buffer.get_token_buffer(slot_idx).get_base_ptr(),
                                     mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                }
                __syncwarp();

                // Read top-k indices
                auto dst_expert_idx = lane_idx < kNumTopk ? tma_buffer.get_topk_idx_ptr()[lane_idx] : -1;
                dst_expert_idx -= scaleout_rank_idx * kNumExpertsPerScaleout;
                const int stored_dst_scaleup_rank_idx = 0 <= dst_expert_idx and dst_expert_idx < kNumExpertsPerScaleout ?
                    dst_expert_idx / kNumExpertsPerRank : -1;

                // Write the per-scale-up channel index for this token
                int linked_list_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = stored_dst_scaleup_rank_idx - j * 32;
                    const bool valid = 0 <= src_lane_idx and src_lane_idx < 32;
                    const auto exchanged = ptx::exchange(is_local ? stored_local_counters[j] : stored_remote_counters[j],
                                                         valid ? src_lane_idx : 0);
                    linked_list_idx = valid ? exchanged : linked_list_idx;
                }
                if (not kReuseSlotIndices and lane_idx < kNumTopk) {
                    tma_buffer.get_linked_list_idx_ptr()[lane_idx] = transform_linked_list_idx(fifo_idx(is_local, linked_list_idx));
                    ptx::tma_store_fence();
                }
                __syncwarp();

                // Deduplicate for scale-up ranks
                int stored_dst_slot_idx = -1;
                const auto dst_slot_idx_ptr = dst_buffer_slot_idx +
                    recv_scaleout_rank_idx * (kNumMaxTokensPerChannel * kNumTopk) + slot_idx * kNumTopk;
                if constexpr (kReuseSlotIndices) {
                    if (lane_idx < kNumTopk)
                        stored_dst_slot_idx = __ldg(dst_slot_idx_ptr + lane_idx);
                } else {
                    if (ptx::deduplicate(stored_dst_scaleup_rank_idx, lane_idx) and stored_dst_scaleup_rank_idx >= 0)
                        stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_scaleup_rank_idx, 1);
                }
                __syncwarp();

                // Issue TMAs
                if (stored_dst_slot_idx >= 0) {
                    const auto dst_ptr = gin.get_sym_ptr<ncclTeamTagLsa>(
                        scaleup_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_scaleup_rank_idx);
                    ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                __syncwarp();

                // Add per-scale-up counter
                EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Invalid number of scale-up peers");
                using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
                const auto scaleup_send_mask = ptx::reduce_or(
                    stored_dst_scaleup_rank_idx >= 0 ? (mask_t(1) << stored_dst_scaleup_rank_idx) : mask_t(0));
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const int sent = (scaleup_send_mask >> (j * 32 + lane_idx)) & 1;
                    stored_local_counters[j] += is_local ? sent : 0;
                    stored_remote_counters[j] += is_local ? 0 : sent;
                }

                // Record metadata at forward
                if constexpr (not kReuseSlotIndices) {
                    const auto metadata_ptr = token_metadata_at_forward +
                        fifo_idx(is_local, is_local ? num_local_processed : num_remote_processed) * kNumForwardMetadataDims;
                    if (ptx::elect_one_sync()) {
                        metadata_ptr[0] = tma_buffer.get_src_token_global_idx_ptr()[0];
                        metadata_ptr[1] = slot_idx == (end_slot_idx - 1);
                    }
                    if (lane_idx < kNumTopk) {
                        metadata_ptr[2 + lane_idx] = stored_dst_scaleup_rank_idx;
                        metadata_ptr[2 + kNumTopk + lane_idx] = stored_dst_slot_idx;
                        dst_slot_idx_ptr[lane_idx] = stored_dst_slot_idx;
                    }
                }
                num_local_processed += is_local, num_remote_processed += not is_local;
                __syncwarp();
            }
        }

        // Ending mark of the forward list, and the linked lists' ending positions
        if constexpr (not kReuseSlotIndices) {
            if (ptx::elect_one_sync()) {
                token_metadata_at_forward[num_remote_processed * kNumForwardMetadataDims] = -1;
                token_metadata_at_forward[(kTop - num_local_processed) * kNumForwardMetadataDims] = -1;
            }
            const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks)
                    ptx::st_relaxed_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), layout::pack_forward_fifo_tails<kTop>(
                        stored_remote_counters[i], stored_local_counters[i]));
            }
        }
        __syncwarp();

        // All the chunks landed: move the shadows past them, and reset the local tail
        if (lane_idx < kNumSignalsPerChannel)
            gin.gin.increaseSignalShadow(signal_id(lane_idx), static_cast<uint64_t>(num_signal_puts));
        if (lane_idx < kNumScaleoutRanks)
            *workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx) = 0;
        __syncwarp();
    }

    // Scale-up barrier to ensure data arrival
    // As scale-out tokens have already been consumed by forwarders, no need to do scale-out barrier again
    comm::unordered::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                                 kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag1, true, true, false>(
        gin, workspace_layout, scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx, /* do not scale-out */ false, true);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean scale-up counters
    EP_STATIC_ASSERT(kNumScaleupRanks <= kNumThreads, "Insufficient threads");
    if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumScaleupRanks)
        workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
}

}  // namespace deep_ep::elastic
