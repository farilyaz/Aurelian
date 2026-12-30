"""Verify the saved results against upstream without training or CT access."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

from evaluate import load_benchmark, load_alarms, score, load_strata, summarize

root = Path("upstream/results")
bench = load_benchmark(root / "switchbench_natural_v1_events.json", "patches")
strata = load_strata(root / "switchbench_natural_v1_leaderboard/strata_sf.json")
splits = json.loads(Path("folds.json").read_text())
new = {p for p in splits if splits[p] == []}
expected = json.loads(Path("summary.json").read_text())
for name in ("baseline", "forest", "ct", "ct-pp", "ct-ens"):
    if name not in expected:
        continue
    result = score(
        bench, load_alarms(Path(name + "_alarms.json"), bench, detector=name)
    )
    assert result["coverage"]["patches"] == [237, 237]
    for group, subset in [("full", splits), ("new", new)]:
        actual = summarize(result, strata, subset)
        assert actual == expected[name][group], (name, group, actual)
        print(name, group, actual)
diag = json.loads(Path("diagnostic.json").read_text())["events"]
assert len(diag) == 294 and sum(r["hit"] for r in diag) == 47
miss = [r["local_max_score"] for r in diag if not r["hit"]]
assert len(miss) == 247 and sum(s >= 0.7 for s in miss) == 31
print("diagnostic", len(diag), "events,", sum(r["hit"] for r in diag), "hits,",
      sum(s >= 0.7 for s in miss), "misses >= 0.7")
