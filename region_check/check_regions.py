"""Re-score rejected coloring pages with the branch's scorer, and count regions with a 1 px dilation.

Run from the vLLM-Omni repo root at the PR head:
    PYTHONPATH=. python <artifacts>/region_check/check_regions.py <artifacts>
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from benchmarks.agentic.scorers.coloring import MIN_REGION_AREA, MIN_REGIONS, _luminance, score_coloring_page
from benchmarks.agentic.steps import PAGE_FORMATS


def regions_dilated(lum, area, px=1):
    paper = ~ndimage.binary_dilation(lum < 128, iterations=px)
    lab, n = ndimage.label(paper)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    keep = sizes >= area * lum.size
    keep[0] = False
    keep[border] = False
    return int(keep.sum())


art = Path(sys.argv[1])
for path in sorted((art / "region_check" / "images").glob("*.png")):
    run_tail, image_id = path.stem.split("__")
    run = next(d for d in art.iterdir() if d.name.endswith(run_tail))
    row = next(r for r in json.loads((run / "results.json").read_text())["results"] if r["id"] == image_id)
    meta = row["meta"]
    image = Image.open(path).convert("RGB")
    s = score_coloring_page(image, target_aspect=PAGE_FORMATS[meta["format"]]["aspect"], complexity=meta["complexity"])
    lum = _luminance(np.asarray(image, dtype=np.float32))
    failed_then = [k for k, v in row["score"]["checks"].items() if v is False]
    failed_now = [k for k, v in s.checks.items() if not v]
    print(
        f"{run.name[-16:]} {image_id:22s} {meta['complexity']:8s} failed in run: {','.join(failed_then):14s} "
        f"failed at head: {','.join(failed_now) or '-':14s} regions {s.closed_regions:3d} "
        f"(need {MIN_REGIONS[meta['complexity']]}), with 1px dilation {regions_dilated(lum, MIN_REGION_AREA[meta['complexity']])}"
    )
