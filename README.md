# Agentic image benchmark: run artifacts for the PR1 pull request (RFC vllm-project/vllm-omni#12414)

H100 80GB HBM3; servers vLLM 0.33.0, vLLM-Omni 0.1.dev4171+gc958c8f5f (`server_checks/servers.txt`). Each run directory holds the
benchmark's own `summary.json` (with `benchmark_revision`, `num_gpus`, `gpu_hour_price` for the
final runs), `results.json` (per-image measured values and verdicts), `steps.json` (exact
requests), `thumbs/` (384 px JPEG of every output) and, for the final runs, `images/` (every
output at full resolution as lossless WebP, pixel-identical to the PNG the benchmark saved) and
`run.log` (the terminal report as printed). Internal host addresses are replaced by `<host>`.

| Directory | Model | GPUs | Dataset | Images | Benchmark code |
| --- | --- | --- | --- | --- | --- |
| `MiniMaxAI_MiniMax-H3-Image_20261229T152447Z` | MiniMax-H3-Image | 2 (TP 2) | `coloring_page` | 101 | `1d4569a26` (final) |
| `MiniMaxAI_MiniMax-H3-Image_20261229T152802Z` | MiniMax-H3-Image | 2 (TP 2) | `photo_edit` | 102 | `1d4569a26` (final) |
| `Qwen_Qwen-Image-Edit_20261229T153213Z` | Qwen-Image-Edit | 4 (CFG-parallel 2 × Ulysses 2) | `photo_edit` | 102 | `1d4569a26` (final) |
| `MiniMaxAI_MiniMax-H3-Image_20261229T042057Z` | MiniMax-H3-Image | 2 | old built-in `coloring_page`, before the threshold fix | 100 | earlier revision |
| `Qwen_Qwen-Image-Edit_20261229T130349Z` | Qwen-Image-Edit | 1 | `photo_edit`, first 15 edits | 15 | earlier revision |

The three final runs ran one after another on one node (15:24–15:55 UTC), so none shared it.

- `*/images/`: all 305 outputs of the final runs at full resolution; every score in the PR can be
  recomputed from them with the PR head's scorers (round-three degradation is visible here).
- `rescore_runs.py` and `rescore_output.txt`: re-scores every final-run image from `images/` with
  the PR head's scorers; all 305 verdicts and both preservation medians match the recorded ones.
- `head_smoke/`: a short run at the PR head (`cd3c066f1`, recorded in each `summary.json`) against the
  MiniMax-H3-Image server on both endpoints (4 coloring pages, 2 edit tasks), with images and logs.
- `compare_edit.html`: all 34 edit tasks of the final runs side by side with `preserved` and
  `change`. Open locally.
- `region_check/`: every rejected coloring page at full resolution; `check_regions.py` re-scores
  them with the PR head's scorer and counts regions with a 1 px dilation; `output.txt`.
- `gpu_count_check/`: the same 15 edits on 1 vs 4 GPUs at full resolution (the 4-GPU images are
  byte-identical to the final Qwen run), `compare_gpu_counts.py`, `output.txt` (median
  similarity 0.9866).
- `server_checks/servers.txt`: container image, launch command, GPUs and vLLM / vLLM-Omni / torch /
  CUDA versions of both servers, and the GPU model and driver.
- `server_checks/h3_step_count_400.txt`: the server rejecting `num_inference_steps=20`.
- `server_checks/gpu_memory.txt`: peak GPU memory per final run; raw samples in
  `gpu_memory_samples.csv.gz` (`nvidia-smi memory.used` every 0.5 s; node clock is UTC−8).

Run the scripts from the vLLM-Omni repo root at the PR head with `PYTHONPATH=.`.
Throughput in the PR is successful images ÷ `wall_s` × 60 from the `summary.json` files (no final run had request errors, so this equals all images).
