#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

struct llama_model;

// asynchronous SSD streaming of MoE expert weights
//
// MoE expert tensors (ffn_{gate,up,down,gate_up}_exps) that live in mmap-backed host memory are
// treated as a demand-paged cache over the model file:
//
//   - the mapped expert regions are advised MADV_RANDOM so that a sparse expert access does not
//     trigger kernel readahead of neighboring experts
//   - the router output (ffn_moe_topk) of each MoE layer is observed during graph evaluation and
//     the selected expert slices are prefetched by background threads (madvise WILLNEED + page
//     touch), overlapping SSD reads with compute
//   - an online expert activation matrix (cross-layer co-activation counts, in the spirit of
//     MoE-Infinity) predicts the experts of the next layers so their weights are fetched ahead
//     of the router decision
//   - optionally, the total resident memory of expert weights is bounded: least-recently-used
//     expert slices are dropped with MADV_DONTNEED (the mapping is read-only, so dropped pages
//     are simply refaulted from disk on the next access)

struct llama_moe_stream_params {
    size_t cache_bytes;   // resident budget for expert weights, 0 = unlimited
    int    n_prefetch;    // how many layers ahead to prefetch predicted experts
    int    n_threads;     // number of background prefetch threads
};

struct llama_moe_streamer {
    llama_moe_streamer(const llama_model & model, const std::vector<std::pair<void *, size_t>> & mmap_ranges, const llama_moe_stream_params & params);
    ~llama_moe_streamer();

    llama_moe_streamer(const llama_moe_streamer &) = delete;
    llama_moe_streamer & operator=(const llama_moe_streamer &) = delete;

    // false if no mmap-backed expert tensors were found
    bool active() const;

    // whether this tensor is a router output that should be observed during evaluation
    bool want(const ggml_tensor * t) const;

    // consume the selected expert ids of one MoE layer (I32 [n_expert_used, n_tokens])
    void on_router(const ggml_tensor * t);

private:
    struct slice {
        uint8_t * base;
        size_t    size;
    };

    struct expert_unit {
        std::vector<slice> slices; // one per expert tensor of the layer
        size_t   bytes    = 0;
        uint64_t last_use = 0;
        bool     resident = false;
        bool     queued   = false;
    };

    struct layer_units {
        int il;
        std::vector<expert_unit> experts;
        std::vector<uint64_t>    freq;  // per-expert activation counts
        std::vector<uint32_t>    trans; // co-activation counts to the next MoE layer [n_expert x n_expert_next]
    };

    int  find_layer(const ggml_tensor * t) const;
    void enqueue(int lidx, uint32_t eid, bool front);
    void prefetch_predicted(int lidx, const int32_t * ids, int n_used, int n_tokens);
    void enforce_budget();
    void worker_loop();

    llama_moe_stream_params params;

    size_t page_size = 0;

    uint32_t n_expert      = 0;
    uint32_t n_expert_used = 0;

    std::vector<layer_units> layers;
    std::vector<int>         layer_pos; // il -> index into layers, -1 if not streamed

    // guards expert states, queue, stats and prediction state
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<std::pair<int, uint32_t>> queue;
    bool stopping = false;

    std::vector<std::thread> workers;

    uint64_t tick           = 0;
    size_t   resident_bytes = 0;

    // previous router observation (for co-activation updates)
    int                  prev_lidx = -1;
    std::vector<int32_t> prev_ids;
    int                  prev_n_used  = 0;
    int                  prev_n_tokens = 0;

    std::vector<std::pair<uint64_t, uint32_t>> scores;

    // stats
    uint64_t n_sel          = 0;
    uint64_t n_sel_resident = 0;
    uint64_t n_prefetched   = 0;
    uint64_t bytes_fetched  = 0;
    uint64_t bytes_evicted  = 0;
};

// per-context eval callback hook that chains an optional user callback after the streamer
struct llama_moe_stream_hook {
    llama_moe_streamer * streamer = nullptr;

    ggml_backend_sched_eval_callback cb_user = nullptr;
    void * cb_user_data = nullptr;
};

bool llama_moe_stream_eval_cb(struct ggml_tensor * t, bool ask, void * user_data);
