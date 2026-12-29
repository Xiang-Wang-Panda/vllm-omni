"""Re-score the final runs from the published images with the PR head's scorers.

Run from the vLLM-Omni repo root at the PR head:  PYTHONPATH=. python rescore_runs.py <artifacts dir>
Edit sources for round 1 are drawn by the benchmark itself; later rounds use the previous
round's published output. Prints each run's acceptance and preservation next to the recorded values.
"""

import json
import statistics
import sys
from pathlib import Path

from PIL import Image

from benchmarks.agentic import dataset
from benchmarks.agentic.scorers import SCORERS

art = Path(sys.argv[1])
runs = sorted(d for d in art.iterdir() if (d / "images").is_dir() and (d / "results.json").is_file())
for run in runs:
    recorded = {r["id"]: r for r in json.loads((run / "results.json").read_text())["results"]}
    steps = {s.id: s for s in dataset.load(json.loads((run / "summary.json").read_text())["datasets"][0]).steps}
    agree, passed, keep = 0, 0, []
    for rid, row in recorded.items():
        step = steps[rid]
        image = Image.open(run / "images" / f"{rid}.webp").convert("RGB")
        if step.meta.get("source_from_step"):
            prev = rid.rsplit("-e", 1)[0] + f"-e{step.meta['source_from_step']}"
            step.meta = {**step.meta, "source_image": str(run / "images" / f"{prev}.webp")}
        score = SCORERS[step.subtype](image, step)
        passed += score.passed
        agree += score.passed == row["passed"]
        k = score.to_dict().get("keep_similarity")
        if k is not None:
            keep.append(k)
    s = json.loads((run / "summary.json").read_text())
    line = f"{run.name}: verdicts match {agree}/{len(recorded)}; accepted {passed / len(recorded):.3f} (recorded {s['pass_rate']})"
    if keep:
        rec = s["subtypes"]["photo_edit"]["keep_similarity"]["median"]
        line += f"; preserved median {statistics.median(keep):.2f} (recorded {rec})"
    print(line)
