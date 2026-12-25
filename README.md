# llama.cpp-gp100: llama.cpp for Tesla P100 (sm_60)

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) for NVIDIA Pascal **sm_60**:
the Tesla P100 (GP100, 16 GB HBM2). The P100 has no tensor cores and no `dp4a`, but runs half-precision FMA
on `half2` pairs (HFMA2) at twice its fp32 rate. This fork serves large mixture-of-experts and hybrid models on a
cluster of these cards: HFMA2-backed dense/MoE/i-quant kernels, planar weight layouts, fused decode/GDN/DFlash2
graphs, a host expert tier, and 3-node pipelined prefill + RoCE cache pull.

The branch `sm60` tracks upstream `ggml-org/llama.cpp` ([`26d4e0308`](https://github.com/ggml-org/llama.cpp/commit/26d4e0308)),
with identical `GGML_TYPE_COUNT` (`144`) to upstream.

## Supported models and measured speeds

Measured on 2x Tesla P100 16 GB per node (CUDA 12.9, driver 580, locked clocks `1328/715 MHz`):

| model | setup | decode | prefill |
|---|---|---|---|
| **NemoChonk-Nano-95B-A7B** (`nemochonk`, `MXFP4_MOE_NM5` + `mtp-nm7-64k`) | 3-node 6x P100 SPMD `TP=6` (K3 RoCEv2 `:9600`), `400K` context (`q8_0`/`q8_0` KV) | `141.94 tok/s` peak / `138.37 tok/s` live 4-domain mean | `2,241.5 tok/s` (`pp~16K`) / `2,173.7 tok/s` (`pp~60K`) |
| **Qwen4-35B-A3B** (`qwen4exp`, `UD-Q4_K_XL` + `DFlash2 Q8_0`) | 1 node 2x P100 `-sm tensor -ts 1,1`, `262K` context (`q4_0`/`q4_0` KV), `per_layer_token_embd=CPU` | `85.7 tok/s` `tg128` (`no spec`); `88–154 tok/s` cluster / `166 tok/s` peak math (`DFlash2 Q8_0`, `n_max=7`, `p_cum=0.05`) | `1,437–1,493 tok/s` (1 node); `~3,000 tok/s` HTTP / `3,301 tok/s` peer (3-node 64K RoCE `:9555`) |
| **DeepSeek-V4.1-Flash** (`deepseek41`, `IQ2_XXS` + `DSpark-Q8F16` + Engram `IQ4_NL`) | 3-node 6x P100 SPMD `TP=6` (`262K` `q8_0`/`q8_0` KV, `POOLS=2` 24 physical cores) | `40.83–45.97 tok/s` (`71.5 ms` verify / `78.4 ms` total) | `331.2 tok/s` (`2.5K`) |
| **GLM-5.3-Flash** (`glm5-next`, `Q2_K_S`) | 1 node 2x P100 `-sm layer`, `64K` context, MTP drafting | `126 ms` / draft round (1K) | `58.5 tok/s` (16K) |
| **Inkling-2-Mini** (`dspark`, `NVFP4`) | `sm_60` NVFP4 + `DSpark` drafter | `NVFP4` / folded `DSpark` head | `sm_60` MMVQ/MMID |

## Key features

- **3-node SPMD & K3 RoCEv2 AllReduce** (`k3-ibverbs-host.cpp`, `server-spmd.cpp`). Custom RDMA/ibverbs 3-node `TP=6` AllReduce (`GGML_CUDA_K3_PEERS`, `GGML_CUDA_K3_CTRL_RDMA=1`, `GGML_CUDA_K3_AUTO_IDLE=1` auto-start/stop spinning threads), phantom remote-device Meta backend, Cork/Uncork RPC batching, `Q5_0->F16` cache with OOM auto-evict retry, `FUSED_MMID_IQ_GLU` + `even384` MoE split (`LLAMA_DS41_MOE_EVEN384=1`), sharded `engram_kv`/direct 4-thread dequant pool, and `mmid-mxfp4-sm60.cu` / `mmvq-f16-sm60.cu` (A16 `Q8_0`/`Q4_0`/`Q5_0`) kernels (verified spill-free on `sm_60`).
- **sm_60 HFMA2 kernels.** Dedicated mat-vec and `MUL_MAT_ID` kernels for `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` (`mmvq-kquant-sm60.cu`, `mmid-f16-sm60.cu`), `MXFP4` (`mmid-mxfp4-sm60.cu`), `Q8_0`/`Q4_0`/`Q5_0` A16 (`mmvq-f16-sm60.cu`), K-quant (`Q2_K`/`Q3_K` in `mmid-kq-sm60.cu`), i-quants (`IQ1`/`IQ2`/`IQ3` in `mmid-iq-sm60.cu`), and `NVFP4`, all verified spill-free (`STACK:0`).
- **Planar fused decode engine** (`fn-engine.cu`, `fn-moe-kq.cu`). In-place planar repacks (`P8` `Q8_0`, `P4` `Q4_0`, `P6` `Q6_K`), fused GDN input/output (`fn_gdn_out`, `GDN_REPLAY_GATHER`), fused hyper-connection mix & `fn_ar_hc` P2P all-reduce epilogue, fused F32 router TopK (`topk-moe.cu`), fused `n=1` K-quant gate+up+SwiGLU & `nsuper == 1` down kernels, and CUDA graph capture/replay (`GGML_CUDA_GRAPHS_PRE_VOLTA=1`).
- **Drafters & speculation.** `DFlash2` block diffusion drafting (`attn_mix` tap, tensor-parallel `preselect_ids_dflash2` gather, `pos=0` skip, `p_cum` verify-length buckets, SWA-bounded peer tail replay, `fn_dflash2_*` kernels), `MTP` with reduced draft vocab (`tools/mtp_vocab_build.py`), `DSpark`, and async lookahead (`LLAMA_SPEC_AHEAD=1`).
- **3-node RoCE prefill & L2/L3 prompt caching.** Pipelined multi-node prefill (`LLAMA_PREFILL_PEER_SERVE=9555`, `LLAMA_PREFILL_PEER_SPLIT`), S4 RoCE cache pull (`LLAMA_PEER_CACHE_PULL=1`), SATA SSD L3 `.lpc` persistence (`LLAMA_CACHE_DISK_DIR`), checkpoint spread (`--checkpoint-spread`), and on-demand vision projector (`LLAMA_MMPROJ_ON_DEMAND=1`).
- **Hot/cold experts with a host tier.** Frequently routed experts live in VRAM (`LLAMA_EXPERT_HOT`, `LLAMA_EXPERT_HOT_LAYERS`, `LLAMA_EXPERT_ORDER`), cold experts in pinned host memory (`-ot "..._exps_cold=CUDA_Host"`) computed by NUMA-aware AVX-512/AVX2 host workers (`moe-host-cpu.cpp`) with live expert caching (`expert-cache.cu`).
- **Sparse attention & RPC.** `GGML_OP_FLASH_ATTN_SEL` over `f16`/`q8_0`/`q4_0` KV caches, radix top-k (`top-k.cu`), and RPC host-pinned buffer types (`RPC<i>[host:port]_Host`).

## Build

CUDA 12.x and a driver supporting Tesla P100 (`580` tested). `GGML_NATIVE=ON` builds AVX-512 host-tier kernels for the build machine.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_NO_VMM=ON \
    -DGGML_RPC=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server ggml-rpc-server llama-bench llama-perplexity test-backend-ops llama-quantize
```

A CPU-only build (`-DGGML_CUDA=OFF`) builds and runs the CPU references of the added ggml ops.

## Serving examples

**Qwen4-35B-A3B, 2x P100 tensor split, `262K` context, `DFlash2 Q8_0`, 3-node RoCE `:9555` prefill & L3 disk cache:**

```sh
CUDA_DEVICE_MAX_CONNECTIONS=32 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_COPY_P2P=1 \
GGML_CUDA_AR_COPY_CHUNK_BYTES=524288 GGML_CUDA_GRAPHS_PRE_VOLTA=1 GGML_CUDA_HOST_NUMA=1 \
LLAMA_SPEC_AHEAD=1 LLAMA_IDX_CACHE_TYPE=q8_0 LLAMA_KV_PAD_GEOM=8 LLAMA_MTP_KV_ONLY=1 \
LLAMA_DFLASH2_SKIP_POS0=1 LLAMA_DFLASH2_LEN_BUCKETS=1 LLAMA_PREFILL_PEER_SERVE=9555 \
LLAMA_PREFILL_PEER_SPLIT=14,28 LLAMA_PEER_CACHE_PULL=1 LLAMA_MMPROJ_ON_DEMAND=1 \
./llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
    --spec-draft-p-min 0.0 --spec-draft-p-cum 0.05 --spec-draft-sampling probabilistic \
    --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf --image-min-tokens 512 --image-max-tokens 1536 \
    -ngl 999 -fa on --fit off -sm tensor -ts 1,1 -ot "per_layer_token_embd=CPU" -lm none \
    -c 262144 -b 2048 -ub 1024 -ubd 256 -t 8 --parallel 1 --cache-ram 49152 \
    -ctk q4_0 -ctv q4_0 --spec-draft-type-k f16 --spec-draft-type-v f16 \
    --ctx-checkpoints 8 --checkpoint-min-step 1024 --slot-prompt-similarity 0.05 \
    --checkpoint-spread --graph-slots 12 --jinja --host 0.0.0.0 --port 8080
```

**DeepSeek-V4.1-Flash, 1 node 2x P100 (`-sm layer`), `262K` context, hot/cold host tier:**

```sh
GGML_CUDA_MOE_HOST_THREADS=40 GGML_CUDA_MOE_HOST_NUMA_INTERLEAVE=1 GGML_CUDA_MOE_HOST_POOLS=1 \
GGML_CUDA_MOE_HOST_PROMPT=1 GGML_CUDA_COLD_PREFETCH_SLOTS=2 GGML_CUDA_COLD_PREFETCH_MIN_TOK=33 \
LLAMA_EXPERT_ORDER=ds41_expert_order.json LLAMA_EXPERT_HOT=18 LLAMA_EXPERT_HOT_LAYERS=... \
LLAMA_UBATCH_SMALL_MAX=96 LLAMA_SPEC_AHEAD=0 LLAMA_DSV41_LAYER_SKIP=2 LLAMA_LAZY_WARM=1000 \
./llama-server -m DeepSeek-V4.1-Flash-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
    -ngl 999 -fa on --fit off -sm layer -ts 1,1 -lm none -lzm on -c 262144 -b 3072 -ub 1536 -t 2 \
    --parallel 1 --cache-ram 16384 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 8 \
    --checkpoint-min-step 6144 --slot-prompt-similarity 0.05 --checkpoint-spread \
    --jinja --host 0.0.0.0 --port 8080
```

## Repository notes

- `tests/test-backend-ops` covers the added ops and `sm_60` kernels; `tests/test-backend-copy-order`,
  `tests/test-rpc-graph-cache.sh`, `tests/test-ckpt-spread`, `tests/test-loop-guard`, `tests/test-server-prompt-cache`,
  and `tests/llama-context` cover the scheduler, RPC, server prompt cache, and context changes.
- Linux only; the kernels assume `sm_60` (no `dp4a`, HFMA2). The planar decode engine and P2P all-reduce are built
  for one sequence (`--parallel 1`) across two GPUs per node.

For everything else (other backends, model support, server API, bindings) see upstream's
[README](https://github.com/ggml-org/llama.cpp#readme) and [docs](https://github.com/ggml-org/llama.cpp/tree/master/docs).

## License

MIT, as upstream (see [LICENSE](LICENSE)).
