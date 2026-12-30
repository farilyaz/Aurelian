"""Verify the saved results against upstream without training or CT access."""

import json
from pathlib import Path
from evaluate import load_benchmark, load_alarms, score, load_strata, summarize

root = Path("upstream/results")
bench = load_benchmark(root / "switchbench_natural_v1_events.json", "patches")
strata = load_strata(root / "switchbench_natural_v1_leaderboard/strata_sf.json")
splits = json.loads(Path("folds.json").read_text())
new = {p for p in splits if splits[p] == []}
expected = json.loads(Path("summary.json").read_text())
for name in ("baseline", "forest", "ct", "ct-pp"):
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
