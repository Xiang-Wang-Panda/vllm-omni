"""Same 15 edit requests and seed, Qwen-Image-Edit on 1 GPU vs 4 GPUs (CFG-parallel 2 x Ulysses 2).

Similarity is the PR's own measure (normalised grey correlation on a 160x160 grid, 0..1).
Run from the vLLM-Omni repo root:  PYTHONPATH=. python compare_gpu_counts.py <this directory>
"""

import statistics
import sys
from pathlib import Path

from PIL import Image

from benchmarks.agentic.scorers.photo_edit import similarity

d = Path(sys.argv[1])
sims = {}
for p in sorted((d / "1gpu").glob("*.png")):
    sims[p.stem] = similarity(Image.open(p), Image.open(d / "4gpu" / p.name))
for k, v in sims.items():
    print(f"{k:22s} {v:.4f}")
print(f"n={len(sims)} min={min(sims.values()):.4f} median={statistics.median(sims.values()):.4f}")
