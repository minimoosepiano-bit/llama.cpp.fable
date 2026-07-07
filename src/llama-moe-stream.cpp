#include "llama-moe-stream.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <sys/mman.h>
    #include <unistd.h>
#endif

//
// OS helpers
//

static size_t moe_stream_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t) ps : 4096;
#endif
}

// disable kernel readahead so that a sparse expert access does not fault in its neighbors
static void moe_stream_advise_random(void * addr, size_t size) {
#if defined(_WIN32)
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
#else
    madvise(addr, size, MADV_RANDOM);
#endif
}

static void moe_stream_advise_willneed(void * addr, size_t size) {
#if defined(_WIN32)
    #if _WIN32_WINNT >= 0x602
    using pfn_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static pfn_t prefetch_fn = (pfn_t)(void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (prefetch_fn) {
        WIN32_MEMORY_RANGE_ENTRY range;
        range.VirtualAddress = addr;
        range.NumberOfBytes  = (SIZE_T) size;
        prefetch_fn(GetCurrentProcess(), 1, &range, 0);
    }
    #else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
    #endif
#else
    madvise(addr, size, MADV_WILLNEED);
#endif
}

// drop resident pages of a read-only file mapping; they are refaulted from disk on next access
static void moe_stream_release(void * addr, size_t size) {
#if defined(_WIN32)
    // removes the range from the working set (documented behavior for unlocked pages)
    VirtualUnlock(addr, size);
#else
    madvise(addr, size, MADV_DONTNEED);
#endif
}

// only whole pages fully inside the range, to not drop data shared with adjacent tensors
static void moe_stream_release_inner(uint8_t * base, size_t size, size_t page) {
    uintptr_t beg = ((uintptr_t) base + page - 1) & ~(uintptr_t)(page - 1);
    uintptr_t end = ((uintptr_t)(base + size))    & ~(uintptr_t)(page - 1);
    if (end > beg) {
        moe_stream_release((void *) beg, end - beg);
    }
}

// force the pages into memory; performs the actual (synchronous) SSD reads
static void moe_stream_touch(const uint8_t * base, size_t size, size_t page) {
    volatile uint8_t sink = 0;
    for (size_t off = 0; off < size; off += page) {
        sink += base[off];
    }
    if (size > 0) {
        sink += base[size - 1];
    }
    GGML_UNUSED(sink);
}

//
// llama_moe_streamer
//

llama_moe_streamer::llama_moe_streamer(
        const llama_model & model,
        const std::vector<std::pair<void *, size_t>> & mmap_ranges,
        const llama_moe_stream_params & params) : params(params) {
    page_size = moe_stream_page_size();

    n_expert      = model.hparams.n_expert;
    n_expert_used = std::max(1u, model.hparams.n_expert_used);

    if (n_expert < 2 || mmap_ranges.empty()) {
        return;
    }

    const auto in_mapping = [&](const ggml_tensor * t) {
        const uint8_t * data = (const uint8_t *) t->data;
        for (const auto & [addr, size] : mmap_ranges) {
            const uint8_t * beg = (const uint8_t *) addr;
            if (data >= beg && data + ggml_nbytes(t) <= beg + size) {
                return true;
            }
        }
        return false;
    };

    layer_pos.assign(model.layers.size(), -1);

    size_t total_bytes = 0;

    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cands[4] = { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps };

        std::vector<ggml_tensor *> tensors;
        int64_t n_exp_layer = 0;
        for (ggml_tensor * t : cands) {
            if (!t || t->ne[2] < 2 || !ggml_is_contiguous(t)) {
                continue;
            }
            if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || !t->data || !in_mapping(t)) {
                continue;
            }
            if (n_exp_layer == 0) {
                n_exp_layer = t->ne[2];
            }
            if (t->ne[2] != n_exp_layer) {
                continue;
            }
            tensors.push_back(t);
        }

        if (tensors.empty()) {
            continue;
        }

        layer_pos[il] = (int) layers.size();
        layers.emplace_back();

        auto & lu = layers.back();
        lu.il = (int) il;
        lu.experts.resize(n_exp_layer);
        lu.freq.assign(n_exp_layer, 0);

        for (ggml_tensor * t : tensors) {
            moe_stream_advise_random(t->data, ggml_nbytes(t));

            // drop pages faulted in during load so the budget holds from the start
            if (params.cache_bytes > 0) {
                moe_stream_release_inner((uint8_t *) t->data, ggml_nbytes(t), page_size);
            }

            for (int64_t e = 0; e < n_exp_layer; ++e) {
                auto & u = lu.experts[e];
                u.slices.push_back({ (uint8_t *) t->data + e*t->nb[2], t->nb[2] });
                u.bytes += t->nb[2];
            }

            total_bytes += ggml_nbytes(t);
        }
    }

    if (layers.empty()) {
        LLAMA_LOG_WARN("%s: no mmap-backed MoE expert tensors found in host memory, expert streaming disabled\n", __func__);
        return;
    }

    const int n_workers = std::clamp(params.n_threads, 1, 64);

    LLAMA_LOG_INFO("%s: streaming experts of %zu layers from disk (%.2f MiB total, %.2f MiB per expert and layer, budget %.2f MiB, prefetch depth %d, %d threads)\n",
            __func__, layers.size(), total_bytes / 1024.0 / 1024.0,
            layers[0].experts[0].bytes / 1024.0 / 1024.0,
            params.cache_bytes > 0 ? params.cache_bytes / 1024.0 / 1024.0 : 0.0,
            params.n_prefetch, n_workers);

    workers.reserve(n_workers);
    for (int i = 0; i < n_workers; ++i) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

llama_moe_streamer::~llama_moe_streamer() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = true;
    }
    cv.notify_all();
    for (auto & w : workers) {
        w.join();
    }

    if (n_sel > 0) {
        LLAMA_LOG_INFO("%s: expert cache hit rate = %.2f%% (%" PRIu64 " / %" PRIu64 "), fetched %.2f MiB, evicted %.2f MiB\n",
                __func__, 100.0 * n_sel_resident / n_sel, n_sel_resident, n_sel,
                bytes_fetched / 1024.0 / 1024.0, bytes_evicted / 1024.0 / 1024.0);
    }
}

bool llama_moe_streamer::active() const {
    return !layers.empty();
}

int llama_moe_streamer::find_layer(const ggml_tensor * t) const {
    static const char prefix[] = "ffn_moe_topk-";
    const size_t len = sizeof(prefix) - 1;

    if (t->type != GGML_TYPE_I32 || strncmp(t->name, prefix, len) != 0) {
        return -1;
    }

    char * end = nullptr;
    const long il = strtol(t->name + len, &end, 10);
    if (end == t->name + len || *end != '\0' || il < 0 || il >= (long) layer_pos.size()) {
        return -1;
    }

    return layer_pos[il];
}

bool llama_moe_streamer::want(const ggml_tensor * t) const {
    return find_layer(t) >= 0;
}

void llama_moe_streamer::enqueue(int lidx, uint32_t eid, bool front) {
    auto & u = layers[lidx].experts[eid];

    u.last_use = tick;

    if (u.resident || u.queued) {
        return;
    }

    u.queued = true;
    if (front) {
        queue.emplace_front(lidx, eid);
    } else {
        queue.emplace_back(lidx, eid);
    }
    cv.notify_one();
}

void llama_moe_streamer::on_router(const ggml_tensor * t) {
    const int lidx = find_layer(t);
    if (lidx < 0) {
        return;
    }

    const int n_used   = (int) t->ne[0];
    const int n_tokens = (int) t->ne[1];
    if (n_used <= 0 || n_tokens <= 0 || (int64_t) n_used > (int64_t) n_expert) {
        return;
    }

    // sample at most this many tokens for stats and prefetch; large batches touch
    // most experts anyway and are handled well by demand paging
    const int n_cols = std::min(n_tokens, 128);

    std::vector<int32_t> sel((size_t) n_cols * n_used);

    // the tensor can be a non-contiguous view (top-k of argsort), copy row by row
    for (int j = 0; j < n_cols; ++j) {
        ggml_backend_tensor_get(t, sel.data() + (size_t) j*n_used, (size_t) j*t->nb[1], n_used*sizeof(int32_t));
    }

    std::lock_guard<std::mutex> lock(mtx);

    tick++;

    auto & lu = layers[lidx];
    const int64_t n_exp_layer = (int64_t) lu.experts.size();

    // mark and fetch the experts selected for this layer
    std::vector<uint8_t> seen(n_exp_layer, 0);
    for (int j = 0; j < n_cols; ++j) {
        for (int k = 0; k < n_used; ++k) {
            const int32_t e = sel[(size_t) j*n_used + k];
            if (e < 0 || e >= n_exp_layer) {
                continue;
            }
            lu.freq[e]++;
            if (seen[e]) {
                continue;
            }
            seen[e] = 1;
            n_sel++;
            if (lu.experts[e].resident) {
                n_sel_resident++;
            }
            enqueue(lidx, e, /*front =*/ true);
        }
    }

    // update the expert activation matrix with the observed transition
    if (prev_lidx >= 0 && lidx == (prev_lidx + 1) % (int) layers.size() && prev_n_tokens == n_cols) {
        auto & pu = layers[prev_lidx];
        const int64_t n_src = (int64_t) pu.experts.size();
        if (pu.trans.empty()) {
            pu.trans.assign((size_t) n_src * n_exp_layer, 0);
        }
        for (int j = 0; j < n_cols; ++j) {
            for (int a = 0; a < prev_n_used; ++a) {
                const int32_t src = prev_ids[(size_t) j*prev_n_used + a];
                if (src < 0 || src >= n_src) {
                    continue;
                }
                uint32_t * row = pu.trans.data() + (size_t) src*n_exp_layer;
                for (int b = 0; b < n_used; ++b) {
                    const int32_t dst = sel[(size_t) j*n_used + b];
                    if (dst >= 0 && dst < n_exp_layer) {
                        row[dst]++;
                    }
                }
            }
        }
    }

    if (n_tokens <= 32) {
        prefetch_predicted(lidx, sel.data(), n_used, n_cols);
    }

    prev_lidx     = lidx;
    prev_n_used   = n_used;
    prev_n_tokens = n_cols;
    prev_ids      = std::move(sel);
}

// predict the experts of the next layers and queue them behind the current ones
void llama_moe_streamer::prefetch_predicted(int lidx, const int32_t * ids, int n_used, int n_tokens) {
    const int n_layers = (int) layers.size();

    for (int d = 1; d <= params.n_prefetch; ++d) {
        const int tidx = (lidx + d) % n_layers;

        auto & tu = layers[tidx];
        const int64_t n_dst = (int64_t) tu.experts.size();

        scores.resize(n_dst);
        for (int64_t x = 0; x < n_dst; ++x) {
            scores[x] = { 0, (uint32_t) x };
        }

        const auto & lu = layers[lidx];
        if (d == 1 && !lu.trans.empty()) {
            for (int j = 0; j < n_tokens; ++j) {
                for (int k = 0; k < n_used; ++k) {
                    const int32_t e = ids[(size_t) j*n_used + k];
                    if (e < 0 || e >= (int64_t) lu.experts.size()) {
                        continue;
                    }
                    const uint32_t * row = lu.trans.data() + (size_t) e*n_dst;
                    for (int64_t x = 0; x < n_dst; ++x) {
                        scores[x].first += row[x];
                    }
                }
            }
        } else {
            for (int64_t x = 0; x < n_dst; ++x) {
                scores[x].first = tu.freq[x];
            }
        }

        const int64_t n_top = std::min<int64_t>(n_dst, n_expert_used + (n_expert_used + 1)/2);

        std::partial_sort(scores.begin(), scores.begin() + n_top, scores.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });

        for (int64_t i = 0; i < n_top; ++i) {
            if (scores[i].first == 0) {
                break; // no signal yet (cold start)
            }
            enqueue(tidx, scores[i].second, /*front =*/ false);
        }
    }
}

// called with mtx held
void llama_moe_streamer::enforce_budget() {
    // do not evict experts touched within the last few layers, they may be prefetched
    // for a router decision that has not executed yet
    const uint64_t margin = params.n_prefetch + 1;

    while (resident_bytes > params.cache_bytes) {
        expert_unit * victim = nullptr;
        for (auto & lu : layers) {
            for (auto & u : lu.experts) {
                if (!u.resident || u.queued || u.last_use + margin >= tick) {
                    continue;
                }
                if (!victim || u.last_use < victim->last_use) {
                    victim = &u;
                }
            }
        }
        if (!victim) {
            break;
        }
        for (const auto & s : victim->slices) {
            moe_stream_release_inner(s.base, s.size, page_size);
        }
        victim->resident = false;
        resident_bytes  -= victim->bytes;
        bytes_evicted   += victim->bytes;
    }
}

void llama_moe_streamer::worker_loop() {
    for (;;) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return stopping || !queue.empty(); });
        if (stopping) {
            return;
        }

        const auto [lidx, eid] = queue.front();
        queue.pop_front();

        auto & u = layers[lidx].experts[eid];
        const auto slices = u.slices;

        lock.unlock();

        for (const auto & s : slices) {
            moe_stream_advise_willneed(s.base, s.size);
        }
        for (const auto & s : slices) {
            moe_stream_touch(s.base, s.size, page_size);
        }

        lock.lock();

        u.queued = false;
        if (!u.resident) {
            u.resident      = true;
            resident_bytes += u.bytes;
            n_prefetched++;
            bytes_fetched  += u.bytes;
        }

        if (params.cache_bytes > 0 && resident_bytes > params.cache_bytes) {
            enforce_budget();
        }
    }
}

//
// eval callback
//

bool llama_moe_stream_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    const auto * hook = (const llama_moe_stream_hook *) user_data;

    if (ask) {
        bool need = hook->streamer->want(t);
        if (hook->cb_user) {
            need = hook->cb_user(t, true, hook->cb_user_data) || need;
        }
        return need;
    }

    if (hook->streamer->want(t)) {
        hook->streamer->on_router(t);
    }

    if (hook->cb_user && hook->cb_user(t, true, hook->cb_user_data)) {
        return hook->cb_user(t, false, hook->cb_user_data);
    }

    return true;
}
