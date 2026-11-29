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
#include <deep_ep/common/diag_gin.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/layout_unordered.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/combine_utils.cuh>

namespace deep_ep::elastic {

// The slots of one (channel, scale-out peer) pair travel in chunks at fixed slots, one put each.
// SM100 is wire-start bound, so it puts 2 tokens at a time four times first, then 6; the others put 12.
struct CombineChunks {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
    static constexpr int kNumSmall = 4, kSmall = 2, kSize = 6;
#else
    static constexpr int kNumSmall = 0, kSmall = 12, kSize = 12;
#endif
    __device__ __forceinline__ static int size_at(const int& slot) {
        return slot < kNumSmall * kSmall ? kSmall : kSize;
    }
    __device__ __forceinline__ static bool is_end(const int& n) {
        return n <= kNumSmall * kSmall ? n % kSmall == 0 : (n - kNumSmall * kSmall) % kSize == 0;
    }
    __device__ __forceinline__ static int num(const int& n) {
        return n <= kNumSmall * kSmall ? math::ceil_div(n, kSmall) : kNumSmall + math::ceil_div(n - kNumSmall * kSmall, kSize);
    }
};

// The poster's view of a channel's stream to a peer: the slots written so far, and this bit once all are
static constexpr int kCombineStreamDoneBit = 1 << 30;

template <bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs, int kNumChannelsPerSM,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kDebugChecks,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32),
          int kNumScaleupUpdateInterval = 3,
          int kNumChannels = kNumChannelsPerSM * kNumSMs,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          int kNumSlotsPerChannel = kNumMaxTokensPerChannel * (kAllowMultipleReduction ? 1 : kNumTopk),
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumThreads = (2 * kNumChannelsPerSM + 1) * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          bool kUseScaleupRankLayout = use_rank_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>(),
          int kNumTokensInScaleupLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>()>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_unordered_combine_impl(nv_bfloat16* x,
                    float* topk_weights,
                    int* src_metadata,
                    int* psum_num_recv_tokens_per_scaleup_rank,
                    int* token_metadata_at_forward,
                    int* channel_linked_list,
                    const int* token_map_at_dispatch,
                    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
                    void* buffer, void* workspace,
                    const int scaleout_rank_idx, const int scaleup_rank_idx,
                    int num_reduced_tokens, const int num_combined_tokens) {
    // Utils
    // NOTES: channel `sm_idx * kNumChannelsPerSM + i` is served by scale-up warp `i` and reduce warp `i` of the SM
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;
    EP_STATIC_ASSERT(kNumScaleoutRanks <= 32 and kNumTopk <= 32, "One lane per scale-out peer and per top-k selection");

    // The forward list and the linked lists hold two FIFOs, remote tokens from entry 0 up and local ones from `kTop` down
    // Shape of `token_metadata_at_forward`: `[kNumChannels, kTop + 1, kNumForwardMetadataDims]`
    constexpr int kTop = kNumScaleoutRanks * kNumMaxTokensPerChannel;
    constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;

    // On SM90, a scale-up warp that has sent all its tokens helps the reduce warp of its channel with the local ones
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    constexpr bool kHelpReduce = kAllowMultipleReduction;
#else
    constexpr bool kHelpReduce = false;
#endif

    // Combine vector type selection
    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);

    // Workspaces
    const auto workspace_layout = layout::WorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumScaleupRanks - 1);

    // Shared memory: one TMA buffer per scale-up and reduce warp, then the streams' written slots
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto tma_buffer_layout = layout::BufferLayout<true>(token_layout, 2 * kNumChannelsPerSM, 1, smem);
    const auto tma_buffer = tma_buffer_layout.get_rank_buffer(warp_idx % (2 * kNumChannelsPerSM)).get_token_buffer(0);
    const auto written_slots = static_cast<int*>(tma_buffer_layout.get_buffer_end_ptr());
    for (int i = thread_idx; i < kNumChannelsPerSM * kNumScaleoutRanks; i += kNumThreads)
        written_slots[i] = 0;

    // All the buffer layouts
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleupLayout, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleoutRanks, kNumChannels * kNumSlotsPerChannel, scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleoutRanks, kNumChannels * kNumSlotsPerChannel, scaleout_recv_buffer.get_buffer_end_ptr());

    // Init TMA for scale-up and reduce warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (warp_idx < 2 * kNumChannelsPerSM and ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // NCCL Gin handle: the SM's QP and one signal on it, used by the poster only
    const auto [qp_idx, sharing_mode] = comm::unordered::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM, true>(sm_idx, 0);
    const auto signal_id = static_cast<ncclGinSignal_t>(
        comm::unordered::get_qp_signal_id<kNumSMs, kNumQPs, kNumChannelsPerSM, true>(sm_idx, 0));
    const auto gin = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Flush the previous kernel's puts before this kernel writes `buffer`. Flush all the contexts, as
    // the previous kernel can use a different QP count. SM 0 does not flush, as in the hybrid barrier:
    // it runs the scale-up leg, and a flush on it delays that leg. The grid sync at the start of the
    // entry barrier makes all the SMs wait for the flushes.
    if (sm_idx > 0)
        comm::unordered::flush_gin_contexts<(kNumSMs - 1) * (kNumThreads / 32), kNumTimeoutCycles>(
            nccl_dev_comm, nccl_dev_comm.ginContextCount, (sm_idx - 1) * (kNumThreads / 32) + warp_idx);

    // Debug check: the GIN signals must be in the expected state before the entry barrier
    if constexpr (kDebugChecks & kDebugCheckTokenSync)
        diag::check_gin_signals(nccl_dev_comm, sm_idx * kNumThreads + thread_idx, kNumSMs * kNumThreads);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    // NOTES: this barrier needs a grid sync, as there are channel scale-up tail cleaning before
    comm::unordered::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                                 kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag0, false, true, true>(
        gin, workspace_layout, scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // The local tokens of a channel: their number, and their positions in the local FIFO, taken from a shared-memory
    // cursor so that the reduce warp and its helper reduce each once. The cursor is the local stream's unused
    // `written_slots` word; the helper adds `kCombineStreamDoneBit` to it once it is finished.
    const auto count_local_tokens = [=](const int* forward_list) {
        for (int base = 0; ; base += 32) {
            const int position = base + lane_idx;
            const auto alive = ptx::gather(position <= kTop and __ldg(forward_list + (kTop - position) * kNumForwardMetadataDims) >= 0);
            if (alive != 0xffffffffu)
                return base + __ffs(static_cast<int>(~alive)) - 1;
        }
    };
    const auto take_local_position = [=](int* cursor, const int& num_local) {
        const int position = __shfl_sync(0xffffffffu, lane_idx == 0 ? atomicAdd(cursor, 1) : 0, 0);
        return position < num_local ? position : -1;
    };

    // Reduce a forwarded token over its scale-up peers into the TMA buffer and store it to `dst_ptr`
    const auto reduce_token = [=](const int& stored_src_scaleup_rank_idx, const int& stored_src_slot_idx,
                                  const int& src_slot_idx, void* dst_ptr, const auto& wait_buffer_release) {
        // NOTES: we must do deduplicate and only add once from one rank
        const auto reduce_valid_mask = ptx::gather(
            ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

        // Calculate the source buffer index
        int stored_src_buffer_idx;
        if constexpr (kUseScaleupRankLayout) {
            stored_src_buffer_idx = stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
        } else {
            stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 : lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
        }

        // Reduce, the previous token's store completes before the buffer is overwritten
        int topk_slot_idx[kNumTokensInScaleupLayout];
        compute_topk_slots(topk_slot_idx, reduce_valid_mask,
                           [=](const int& idx) { return ptx::exchange(stored_src_buffer_idx, idx); });
        constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
        combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumScaleoutRanks)>(
            lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
            /* Get source base */ [=](const int& slot_idx) {
                return static_cast<combine_vec_t*>(scaleup_buffer.get_token_buffer(slot_idx, true).get_base_ptr());
            },
            wait_buffer_release);

        // Merge topk weights
        // NOTES: the slot indices must follow the master lane
        stored_src_buffer_idx = ptx::exchange(
            stored_src_buffer_idx, ptx::get_master_lane_idx(ptx::match(stored_src_scaleup_rank_idx)));
        if (stored_src_scaleup_rank_idx >= 0) {
            tma_buffer.get_topk_weights_ptr()[lane_idx] =
                scaleup_buffer.get_token_buffer(stored_src_buffer_idx, true).get_topk_weights_ptr()[lane_idx];
        }
        ptx::tma_store_fence();
        __syncwarp();
        if (ptx::elect_one_sync()) {
            ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
            ptx::tma_store_commit();
        }
        __syncwarp();
    };

    if (warp_idx < kNumChannelsPerSM) {
        // Scale-up warp: send this rank's tokens of the channel to the forwarding scale-up peers, following their
        // linked lists, and publish per-peer tails
        const auto channel_idx = sm_idx * kNumChannelsPerSM + warp_idx;

        // Shift into the right buffer if using rank layout
        if constexpr (kUseScaleupRankLayout)
            scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Expanding send mode must not be backward
        if constexpr (kDoExpandedSend)
            EP_DEVICE_ASSERT(topk_weights == nullptr);

        // Tail issuer
        // `st.release.sys` is pretty slow, so do it by an interval
        int update_counter = 0;
        int stored_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        int stored_old_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        const auto update_tails = [&](const bool& finish = false) {
            ++ update_counter;
            if (finish or update_counter == kNumScaleupUpdateInterval) {
                ptx::tma_store_wait();
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                        // NOTES: we cannot rewrite a finished slot, if the peer is going to clean it. With the
                        // helper, the last tail carries the done bit and the peer cleans after the helper saw it.
                        const int tail = stored_num_tokens_sent[i] | (kHelpReduce and finish ? kCombineStreamDoneBit : 0);
                        if (tail != stored_old_num_tokens_sent[i])
                            ptx::st_release_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), tail);
                        stored_old_num_tokens_sent[i] = tail;
                    }
                }
                update_counter = 0;
            }
            __syncwarp();
        };

        // Shape of `channel_linked_list`: `[kNumChannels, kTop + 1, kNumScaleupRanks]`, two FIFOs per list:
        // the remote scale-out ranks' tokens from entry 0 up, so that their puts start early, then the
        // local ones from `kTop` down. The reduce warps replay the forward list in the same order.
        // Iterate until all scale-up peers finish.
        int dst_scaleup_rank_idx = channel_idx;
        int stored_ll_idx[kNumScaleupRanksPerLane] = {}, stored_ll_step[kNumScaleupRanksPerLane], stored_token_idx[kNumScaleupRanksPerLane];
        #pragma unroll
        for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
            stored_ll_step[i] = 1;
        while (true) {
            // Load token indices in the list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                const auto j = i * 32 + lane_idx;
                const bool valid = i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks;
                const auto list = channel_linked_list + channel_idx * (kTop + 1) * kNumScaleupRanks + j;
                stored_token_idx[i] = valid ? __ldg(list + stored_ll_idx[i] * kNumScaleupRanks) : -1;
                if (stored_token_idx[i] < 0 and stored_ll_step[i] > 0) {
                    stored_ll_idx[i] = kTop, stored_ll_step[i] = -1;
                    stored_token_idx[i] = valid ? __ldg(list + kTop * kNumScaleupRanks) : -1;
                }
            }
            __syncwarp();

            // Check whether all ranks are finished
            bool exited = true;
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                exited &= ptx::all(stored_token_idx[i] < 0);
            if (exited)
                break;

            // Process tokens for all ranks together using bitmask to skip inactive ranks
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up ranks for 64-bit mask");
            using mask_t = std::conditional_t<(kNumScaleupRanks <= 32), uint32_t, uint64_t>;
            mask_t wip_mask = 0;
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                wip_mask |= static_cast<mask_t>(ptx::gather(stored_token_idx[j] >= 0)) << (j * 32);
            while (wip_mask) {
                // Find next active rank after `dst_scaleup_rank_idx` (round-robin)
                const auto start = (dst_scaleup_rank_idx + 1) % kNumScaleupRanks;
                const auto hi_mask = (wip_mask >> start) << start;
                dst_scaleup_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);
                wip_mask ^= static_cast<mask_t>(1) << dst_scaleup_rank_idx;

                // Exchange token index from the owning lane using static partition iteration
                int token_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = dst_scaleup_rank_idx - j * 32;
                    token_idx = src_lane_idx == lane_idx ? stored_token_idx[j] : token_idx;
                }
                token_idx = ptx::exchange(token_idx, dst_scaleup_rank_idx % 32);

                // Get source metadata and decide the destination buffer
                constexpr int kMetadataStride = 2 + kNumTopk;
                const auto src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const auto src_token_idx = src_global_token_idx % kNumMaxTokensPerRank;
                const auto src_scaleout_rank_idx = src_global_token_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                auto token_buffer = [&]() {
                    if constexpr (kUseScaleupRankLayout) {
                        const auto src_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) / kNumTopk;
                        return scaleup_buffer.get_token_buffer(src_slot_idx);
                    } else {
                        const auto master_topk_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) % kNumTopk;
                        return scaleup_buffer
                            .get_rank_buffer(master_topk_idx)
                            .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                    }
                }();
                token_buffer.set_base_ptr(gin.get_sym_ptr<ncclTeamTagLsa>(token_buffer.get_base_ptr(), dst_scaleup_rank_idx));
                EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");

                // Read source indices for expand mode
                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                // 3 cases:
                //  - no-expand, expand + no-reduce
                //  - expand + reduce
                //  - expand + send all
                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));
                    if (ptx::elect_one_sync()) {
                        const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                        ptx::tma_store_wait();
                        ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                    }
                    __syncwarp();
                } else if constexpr (kAllowMultipleReduction) {
                    // Local reduction into shared memory, valid top-k indices sorted to the front
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(topk_slot_idx, reduce_valid_mask,
                                       [=](const int& idx) { return ptx::exchange(stored_topk_slot_idx, idx); });
                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                    combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks)>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                        /* Get source base */ [=](const int& slot_idx) {
                            return math::advance_ptr<combine_vec_t>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                        },
                        /* Wait buffer release */ [=]() {
                            ptx::tma_store_wait();
                            __syncwarp();
                        });
                    ptx::tma_store_fence();
                    __syncwarp();
                } else {
                    // No local reduction, send all data (expanded send)
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        int topk_slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                        if (topk_slot_idx < 0)
                            continue;
                        if (ptx::elect_one_sync()) {
                            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(kDoExpandedSend ? topk_slot_idx : token_idx) * kNumHiddenBytes);
                            ptx::tma_store_wait();
                            ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                            const auto dst_token_buffer = scaleup_buffer
                                .get_rank_buffer(k)
                                .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                            ptx::tma_store_1d(
                                gin.get_sym_ptr<ncclTeamTagLsa>(dst_token_buffer.get_base_ptr(), dst_scaleup_rank_idx),
                                tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                            ptx::tma_store_commit();
                        }
                        __syncwarp();
                    }
                }

                // Write top-k weights (expanded send handled inside the loop above)
                if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + (token_idx * kNumTopk + lane_idx));
                    }
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = value;
                    ptx::tma_store_fence();
                }
                __syncwarp();

                // Issue TMA stores into remote scale-up buffer
                if (not kDoExpandedSend and ptx::elect_one_sync()) {
                    if (no_local_reduce) {
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                    }
                    ptx::tma_store_1d(token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_num_tokens_sent[j] += (j * 32 + lane_idx) == dst_scaleup_rank_idx;
                __syncwarp();
            }

            // Update the tails together
            // NOTES: TMA wait is inside
            update_tails();

            // Move linked list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                stored_ll_idx[i] += stored_token_idx[i] >= 0 ? stored_ll_step[i] : 0;
        }

        // Update for the unissued ones
        update_tails(true);

        // Help the reduce warp with the local tokens, once every scale-up peer has sent all its tokens of the channel
        if constexpr (kHelpReduce) {
            const auto forward_list = token_metadata_at_forward + channel_idx * ((kTop + 1) * kNumForwardMetadataDims);
            int* const cursor = written_slots + warp_idx * kNumScaleoutRanks + scaleout_rank_idx;
            const auto recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumSlotsPerChannel>(channel_idx)
                .get_rank_buffer(scaleout_rank_idx);
            const int num_local = count_local_tokens(forward_list);
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                bool done = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    if (const auto k = j * 32 + lane_idx; j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks)
                        done &= (ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) & kCombineStreamDoneBit) != 0;
                }
                if (is_last_check and not done)
                    printf("DeepEP combine (helper wait) timeout, scale-out: %d, scale-up: %d, channel: %d, lane: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, channel_idx, lane_idx);
                return ptx::all(done);
            });
            for (int position; (position = take_local_position(cursor, num_local)) >= 0; ) {
                const auto entry = forward_list + (kTop - position) * kNumForwardMetadataDims;
                reduce_token(lane_idx < kNumTopk ? __ldg(entry + 2 + lane_idx) : -1,
                             lane_idx < kNumTopk ? __ldg(entry + 2 + kNumTopk + lane_idx) : -1,
                             scaleout_rank_idx * kNumMaxTokensPerRank + __ldg(entry) % kNumMaxTokensPerRank,
                             recv_buffer.get_token_buffer(position).get_base_ptr(),
                             [=]() { ptx::tma_store_wait(); __syncwarp(); });
            }
            ptx::tma_store_wait();
            __syncwarp();
            if (ptx::elect_one_sync())
                atomicAdd(cursor, kCombineStreamDoneBit);
            __syncwarp();
        }
    } else if (warp_idx < 2 * kNumChannelsPerSM) {
        // Reduce warp: replay the dispatch forward list, reduce each token over its scale-up peers into the
        // send slot of its scale-out peer (the receive slot itself for this rank), and publish the written slots
        const auto channel_in_sm = warp_idx - kNumChannelsPerSM;
        const auto channel_idx = sm_idx * kNumChannelsPerSM + channel_in_sm;
        int* const stream_slots = written_slots + channel_in_sm * kNumScaleoutRanks;
        scaleout_send_buffer = scaleout_send_buffer.get_channel_buffer<kNumSlotsPerChannel>(channel_idx);
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumSlotsPerChannel>(channel_idx);
        int slot_of_per_channel[kNumScaleoutRanks] = {};

        token_metadata_at_forward += channel_idx * ((kTop + 1) * kNumForwardMetadataDims);

        // Publish slots `[0, num_slots)` of a remote stream once its TMA stores are complete, at chunk ends only
        // NOTES: called by one lane, after it waited for its stores
        const auto publish = [&](const int& dst, const int& num_slots) {
            if (dst != scaleout_rank_idx and (CombineChunks::is_end(num_slots) or (num_slots & kCombineStreamDoneBit))) {
                __threadfence();
                ptx::st_release_cta(stream_slots + dst, num_slots);
            }
        };
        int last_dst = -1, last_slot = -1;
        const auto wait_last_store = [&]() {
            if (last_dst >= 0 and ptx::elect_one_sync()) {
                ptx::tma_store_wait();
                publish(last_dst, last_slot + 1);
            }
            __syncwarp();
        };

        // Replay the dispatch: the remote FIFO from entry 0 up, then the local one from `kTop` down, as the
        // scale-up warps send. Once the helper took a local position before this warp, the per-peer counts no
        // longer match the list, and this warp waits for the peers' done bits instead.
        int stored_num_tokens_recv[kNumScaleupRanksPerLane] = {}, stored_cached_scaleup_tail[kNumScaleupRanksPerLane] = {};
        int* const cursor = stream_slots + scaleout_rank_idx;
        bool skipped = false;
        for (int i = 0, num_local = -1, next_local = 0; ; ++ i) {
            auto src_token_global_idx = num_local < 0 ? __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims) : -1;
            int local_position = -1;
            if (src_token_global_idx < 0) {
                num_local = num_local < 0 ? count_local_tokens(token_metadata_at_forward) : num_local;
                if ((local_position = take_local_position(cursor, num_local)) < 0)
                    break;
                skipped |= local_position != next_local, next_local = local_position + 1;
                i = kTop - local_position;
                src_token_global_idx = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims);
            }
            const auto src_rank_idx = src_token_global_idx / kNumMaxTokensPerRank;
            const auto src_scaleout_rank_idx = src_rank_idx / kNumScaleupRanks;
            const auto src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
            auto stored_src_scaleup_rank_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + lane_idx) : -1;
            auto stored_src_slot_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + kNumTopk + lane_idx) : -1;

            // Scaleup rank mask
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up peers");
            using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
            const auto scaleup_mask = ptx::reduce_or(
                stored_src_scaleup_rank_idx >= 0 ? (mask_t(1) << stored_src_scaleup_rank_idx) : mask_t(0));
            bool stored_is_scaleup_rank_needed[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_is_scaleup_rank_needed[j] = (scaleup_mask >> (j * 32 + lane_idx)) & 1;

            // Wait all tails to arrive
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                bool arrived = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    arrived &= not stored_is_scaleup_rank_needed[j] or (skipped ?
                        (stored_cached_scaleup_tail[j] & kCombineStreamDoneBit) != 0 : stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j]);
                if (ptx::all(arrived))
                    return true;

                // Reload cached
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto k = j * 32 + lane_idx;
                    stored_cached_scaleup_tail[j] = j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks ?
                        ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) : -1;
                }

                // Timeout (one line per scale-up rank, the other lanes have no state)
                if (is_last_check) {
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                        if (j * 32 + lane_idx >= kNumScaleupRanks)
                            continue;
                        printf("DeepEP combine (scale-up wait) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, lane: %d, recv: %d, tail: %d (wait=%d)\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                               channel_idx, j * 32 + lane_idx,
                               stored_num_tokens_recv[j], stored_cached_scaleup_tail[j], stored_is_scaleup_rank_needed[j]);
                    }
                }
                return false;
            });

            // Increase received count
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_num_tokens_recv[j] += static_cast<int>(stored_is_scaleup_rank_needed[j]);

            if constexpr (not kAllowMultipleReduction) {
                // Without multiple reduction, forward every scale-up peer's data to the scale-out peer
                const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                auto topk_valid_mask = kUseExpandedLayout ?
                    ptx::gather(stored_src_scaleup_rank_idx >= 0) :
                    ptx::gather(ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);
                const int num_valid_topk = __popc(topk_valid_mask);
                if (ptx::elect_one_sync()) {
                    int packed_offset_in_entry = 0;
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        if ((topk_valid_mask & (1u << k)) == 0u)
                            continue;
                        ptx::tma_load_1d(
                            tma_buffer.get_base_ptr(), scaleup_buffer.get_rank_buffer(k).get_token_buffer(src_slot_idx).get_base_ptr(),
                            mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        const int slot = slot_of_per_channel[src_scaleout_rank_idx] + (packed_offset_in_entry ++);
                        const auto dst_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                            scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx) : scaleout_send_buffer.get_rank_buffer(src_scaleout_rank_idx);
                        ptx::tma_store_1d(dst_buffer.get_token_buffer(slot).get_base_ptr(), tma_buffer.get_base_ptr(),
                                          token_layout.get_num_bytes<false>());
                        ptx::tma_store_commit();
                        ptx::tma_store_wait();
                        publish(src_scaleout_rank_idx, slot + 1);
                    }
                }
                __syncwarp();
                slot_of_per_channel[src_scaleout_rank_idx] += num_valid_topk;
            } else {
                // Write into the scale-out send buffer, or the local receive buffer at the token's local position
                const int slot = local_position >= 0 ? local_position : slot_of_per_channel[src_scaleout_rank_idx] ++;
                const auto dst_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                    scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx) : scaleout_send_buffer.get_rank_buffer(src_scaleout_rank_idx);
                reduce_token(stored_src_scaleup_rank_idx, stored_src_slot_idx,
                             src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx,
                             dst_buffer.get_token_buffer(slot).get_base_ptr(), [&]() { wait_last_store(); });
                last_dst = src_scaleout_rank_idx, last_slot = slot;
            }
        }

        // Every stream of the channel is complete
        wait_last_store();
        if (lane_idx < kNumScaleoutRanks)
            publish(lane_idx, slot_of_per_channel[lane_idx] | kCombineStreamDoneBit);
        __syncwarp();

        // Clean scaleup tails, once the helper has read them
        if constexpr (kHelpReduce) {
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                if (is_last_check and ptx::elect_one_sync())
                    printf("DeepEP combine (helper done) timeout, scale-out: %d, scale-up: %d, channel: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, channel_idx);
                return (ptx::ld_acquire_cta(cursor) & kCombineStreamDoneBit) != 0;
            });
        }
        #pragma unroll
        for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
            const auto k = j * 32 + lane_idx;
            if (j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks)
                *workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k) = 0;
        }
        __syncwarp();
    } else {
        // Poster: the only thread that posts on the SM's QP. First count the puts the peers send this SM,
        // which are the chunks of the slots this rank's dispatch assigned to each (channel, peer): the
        // distinct, non-local entries of `token_map_at_dispatch`
        int num_expected_puts = 0;
        #pragma unroll
        for (int c = 0; c < kNumChannelsPerSM; ++ c) {
            const int scan_channel_idx = sm_idx * kNumChannelsPerSM + c;
            int num_slots_per_rank[kNumScaleoutRanks] = {};
            for (int t = lane_idx; t < kNumMaxTokensPerChannel; t += 32) {
                const int token_idx = scan_channel_idx + t * kNumChannels;
                if (token_idx >= num_combined_tokens)
                    continue;
                int packed_entries[kNumTopk];
                #pragma unroll
                for (int k = 0; k < kNumTopk; ++ k)
                    packed_entries[k] = __ldg(token_map_at_dispatch + token_idx * kNumTopk + k);
                #pragma unroll
                for (int k = 0; k < kNumTopk; ++ k) {
                    int rank, slot, channel;
                    unpack_combine_recv_addr(packed_entries[k], rank, slot, channel);
                    bool is_counted = packed_entries[k] >= 0 and rank != scaleout_rank_idx;
                    #pragma unroll
                    for (int prior_k = 0; prior_k < k; ++ prior_k)
                        is_counted &= packed_entries[prior_k] != packed_entries[k];
                    if (is_counted)
                        num_slots_per_rank[rank] += 1;
                }
            }
            #pragma unroll
            for (int r = 0; r < kNumScaleoutRanks; ++ r)
                num_expected_puts += CombineChunks::num(ptx::reduce_add(num_slots_per_rank[r]));
        }
        __syncwarp();

        if (ptx::elect_one_sync()) {
            // A thread-exclusive handle on a QP the SM owns, the mapped mode on a QP shared by SMs
            const auto poster = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx,
                sharing_mode == NCCL_GIN_RESOURCE_SHARING_CTA ? NCCL_GIN_RESOURCE_SHARING_THREAD : sharing_mode);

            // Sweep the streams and put every complete chunk. A put rings the doorbell only when it is the
            // last of a sweep: one doorbell covers all the peers of the QP.
            int posted_slots[kNumChannelsPerSM * kNumScaleoutRanks] = {};
            int num_open_streams = kNumChannelsPerSM * (kNumScaleoutRanks - 1);
            int pending_stream = -1, pending_start = 0, pending_end = 0;
            const auto put = [&](const bool& ring) {
                const int c = pending_stream / kNumScaleoutRanks, dst = pending_stream % kNumScaleoutRanks;
                const auto channel_idx = sm_idx * kNumChannelsPerSM + c;
                poster.put<ncclTeamTagRail>(
                    scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx).get_channel_buffer<kNumSlotsPerChannel>(channel_idx)
                        .get_token_buffer(pending_start).get_base_ptr(),
                    scaleout_send_buffer.get_rank_buffer(dst).get_channel_buffer<kNumSlotsPerChannel>(channel_idx)
                        .get_token_buffer(pending_start).get_base_ptr(),
                    (pending_end - pending_start) * token_layout.get_num_bytes<false>(), dst,
                    ring ? 0 : ncclGinOptFlagsAggregateRequests, ncclGin_SignalAdd{signal_id, 1ull});
            };
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                for (int s = 0; s < kNumChannelsPerSM * kNumScaleoutRanks; ++ s) {
                    int start = posted_slots[s];
                    if (s % kNumScaleoutRanks == scaleout_rank_idx or start < 0)
                        continue;
                    const int written = ptx::ld_acquire_cta(written_slots + s);
                    const int end = written & ~kCombineStreamDoneBit;
                    const bool done = written & kCombineStreamDoneBit;
                    while (start + CombineChunks::size_at(start) <= end or (done and start < end)) {
                        if (pending_stream >= 0)
                            put(false);
                        pending_stream = s, pending_start = start;
                        pending_end = start = std::min(start + CombineChunks::size_at(start), end);
                    }
                    posted_slots[s] = done and start == end ? -1 : start;
                    num_open_streams -= posted_slots[s] < 0;
                }
                if (pending_stream >= 0)
                    put(true), pending_stream = -1;
                if (is_last_check)
                    printf("DeepEP combine (post) timeout, scale-out: %d, scale-up: %d, sm: %d, open streams: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, sm_idx, num_open_streams);
                return num_open_streams == 0;
            });

            // Wait for all the puts of the peers
            const auto target = (*poster.gin.getSignalShadowPtr(signal_id) += static_cast<uint64_t>(num_expected_puts));
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                const auto signal = poster.gin.readSignal(signal_id, comm::unordered::kNumSignalBits, cuda::memory_order_acquire);
                if (comm::unordered::signal_delta(signal, target) >= 0)
                    return true;
                if (is_last_check) {
                    printf("DeepEP combine (scale-out wait all) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                           "sm: %d, signal: %lu, target: %lu, expected: %d\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                           sm_idx, signal, target, num_expected_puts);
                    comm::unordered::report_gin_queue(poster.gin, scaleout_rank_idx, scaleup_rank_idx);
                }
                return false;
            });
        }
        __syncwarp();
    }

    // No barrier at epilogue
}

}  // namespace deep_ep::elastic
