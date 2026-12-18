# 📊 Benchmarking PreludeLM

Start one Qwen4 replica and configure the client as in the [quick start](../README.md). Both benchmarks exercise real model inference. No dataset, application parser or application-specific prompt is required.

## 📝 Token streams

```bash
preludelm bench-tokens --chunk-size 512 --requests 3 --repeat 256 --max-new-tokens 16
```

The driver tokenizes one synthetic text prompt. It warms both modes once and alternates their order across repetitions. The full request submits all IDs at once. The stream sends chunks without waiting between them and reserves a suffix for generation. The backend must report zero prefix reuse in the full request and exact reuse of the aligned prefix in the stream.

The following [medians](tokens.json) are from one A800 80 GB PCIe, Qwen4-35B-A3B BF16, native SGLang sessions, MTP with 3 steps, local HTTP. Each mode ran three times on 2,963 input IDs and generated 16 tokens.

| Mode | Cached tokens | Before seal | Seal to first text | Total time |
|---|---:|---:|---:|---:|
| Full | 0 | 0 ms | 235.6 ms | 322.6 ms |
| 512-token chunks | 2,960 | 1,213.5 ms | 187.3 ms | 1,495.1 ms |

**Use full prefill when all input is already available.** The unpaced test exposes the overhead of serial requests and extra engine calls. Streaming can overlap that work with collection when input arrives over time. Total time includes session setup and teardown. The medians are computed independently.

## 🖼️ Paced frame streams

```bash
preludelm warmup --width 640 --height 352 --frames 8
preludelm bench --width 640 --height 352 --frames 8 --fps 2 --windows 3 \
  --max-new-tokens 64 --policy priority --out results/demo
preludelm verify results/demo/priority --baseline results/demo/full
```

The benchmark replays a generated moving rectangle at the requested rate, first with full prefill and then with incremental prefill. Each window has an independent session. The full path waits for the scheduled boundary. The streaming path can prefill released frames but cannot generate until that same boundary. Both paths use identical templates, frame data, timestamps and sampling settings. `verify` rejects gaps, early submission, cache misses, recomputation, fallback and unmatched input fingerprints.

| Mode | Cached at seal | Seal to first text P50 / P95 | Completion P50 / P95 | Mean decode |
|---|---:|---:|---:|---:|
| Full | 0% | 516 / 567 ms | 942 / 1,042 ms | 146.7 tok/s |
| Priority | 99.74% | 228 / 243 ms | 670 / 720 ms | 152.4 tok/s |

Same hardware and runtime as above. Three paired windows, four seconds per window, 64 output tokens per window and zero fallback. P95 here equals the maximum. This short test measures only the illustrated workload. Sustained load and model quality require separate tests.

### 15-second capture at 720p

```bash
preludelm warmup --width 1280 --height 720 --frames 30
preludelm bench --width 1280 --height 720 --frames 30 --fps 2 --windows 4 \
  --max-new-tokens 64 --policy priority --out results/720p
preludelm verify results/720p/priority --baseline results/720p/full
```

![15-second experiment](../assets/benchmark.svg)

The [720p run](frames-720p.json) used the same engine, sampling, hardware and 3-step MTP as the [short run](frames-640.json). All results use the native engine endpoint. Neither mode goes through the OpenAI gateway.

| Mode | First text P50 / P95 | Last frame to first text P50 / P95 | Completion P50 / P95 | Mean decode |
|---|---:|---:|---:|---:|
| Full | 6,830 / 6,954 ms | 7,330 / 7,454 ms | 7,280 / 7,329 ms | 155.2 tok/s |
| Priority | 255 / 273 ms | 754 / 773 ms | 619 / 703 ms | 171.5 tok/s |

Four paired windows. P95 equals the maximum for each mode. The last image arrives about 500 ms before seal. At seal, 97.48% of input tokens had been acknowledged. The final call reused 99.98% after pending work finished. Both modes had a work ratio of 1.0 and zero fallback. The 25.45× ratio applies to post-seal P95 first text only. It excludes the 15 seconds of collection.

### Other workloads

```bash
preludelm bench --video clip.mp4 --frames 16 --windows 4 --fps 2 \
  --prompt "Describe the camera movement." --policy 1 --out results/video
preludelm verify results/video/1 --baseline results/video/full
```

Use a fresh output directory for each experiment. Choose a constant-rate clip long enough for all windows. The frame rate is a target and the actual interval follows the nearest integer frame stride. Set `--policy 1` for per-frame submission, another positive integer for fixed-size batches, `adaptive` for deadline-aware batching, or `priority` to defer competing prefill while the preceding window decodes. For stable comparisons, hold the model, shape, token budget, hardware and warmup constant.

### Reading the traces

- `comparison.json` contains paired results, configuration and the ratio of full to streaming P95 first-text latencies. Each mode also writes one trace per window and a summary. Model output text and frame contents are excluded.
- `ttft_s` measures time from the planned seal to the first nonempty text chunk. `completion_s` includes response completion and session closure. `last_to_first_s` starts at the arrival of the last encoded frame. Quantiles use the nearest rank.
- `prefilled_fraction` counts input tokens acknowledged before seal. `cached_fraction` counts tokens reused by the final request. `work_ratio` sums prompt minus cached tokens across requests and divides by the final input length. GPU FLOP measurements require separate profiling.
- `mean_decode_tps` averages per-window client throughput after the first text chunk. It is undefined when there is no measurable decode interval. Natural completion lengths may vary even with greedy decoding.
