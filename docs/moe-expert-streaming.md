# MoE expert streaming

Async disk (SSD) streaming of Mixture-of-Experts weights, inspired by systems like MoE-Infinity
and Mem-ascend. It lets MoE models whose expert weights do not fit in RAM run with a bounded
memory footprint, paying for it with SSD reads on expert cache misses.

Only a few experts per layer are active for each token, so most expert weights are cold most of
the time. With `--moe-stream`, expert tensors (`ffn_{gate,up,down,gate_up}_exps`) that live in
mmap-backed system memory are managed as a demand-paged cache over the model file:

- the mapped expert regions are advised `MADV_RANDOM`, so touching one expert does not fault in
  its neighbors through kernel readahead
- full-file prefetch at load time is skipped; dense (attention, shared expert, norm) weights are
  faulted in on first use, expert weights only when routed to
- the router output of every MoE layer is observed during graph evaluation; the selected experts
  plus the experts predicted for the next layers are fetched by background threads
  (`madvise(MADV_WILLNEED)` + page touch), overlapping SSD reads with compute
- prediction uses an online expert activation matrix: cross-layer co-activation counts of experts,
  falling back to per-layer activation frequency while cold
- with `--moe-stream-cache`, resident expert memory is bounded: least recently used expert slices
  are dropped with `MADV_DONTNEED` (the mapping is read-only, so this is safe) and reloaded from
  disk when routed to again

## Usage

```sh
# CPU inference, stream experts, keep at most 8 GiB of expert weights resident
llama-server -m model.gguf --moe-stream --moe-stream-cache 8192

# hybrid: attention/dense on GPU, experts on CPU and streamed from SSD
llama-server -m model.gguf -ngl 99 --cpu-moe --moe-stream --moe-stream-cache 16384
```

| flag | meaning |
| ---- | ------- |
| `--moe-stream` | enable expert streaming (requires mmap; incompatible with `--mlock`) |
| `--moe-stream-cache MIB` | resident budget for expert weights in MiB, 0 = unlimited (implies `--moe-stream`) |
| `--moe-stream-prefetch N` | how many layers ahead to prefetch predicted experts (default 1) |
| `--moe-stream-threads N` | background IO threads (default 4; raise for NVMe) |

Notes:

- experts offloaded to a GPU are not streamed; combine with `--cpu-moe`/`--n-cpu-moe` to keep
  them in system memory
- the cache budget tracks expert slices fetched by the streamer; pages faulted in by large batch
  (prompt) processing are dropped lazily as eviction proceeds, so treat the budget as best effort
- on non-Linux platforms eviction and readahead control degrade gracefully (`MADV_DONTNEED`
  is advisory on macOS, working-set trimming is used on Windows)
- a cache hit-rate summary is logged when the model is freed
