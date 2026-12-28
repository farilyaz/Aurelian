"""Use the upstream kit, including its seed, false-alarm deduplication and event cap."""

from pathlib import Path
import json, sys
import numpy as np

sys.path.insert(0, "upstream")
from tools.switchbench_kit import load_benchmark, load_alarms, score
from tools.switchbench_kit.leaderboard import load_strata, strata_recall
from detector import alarms


def summarize(res, strata, eligible):
    ev = [e for e in res["events"] if e["counted"] and e["patch"] in eligible]
    rows = [r for r in res["patches"] if r["patch"] in eligible]
    neg = sum(r["negative_mm"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    cats = strata_recall(dict(events=ev), strata)
    return dict(
        patches=len(rows),
        hits=sum(e["hit"] for e in ev),
        events=len(ev),
        gradual=[cats["gradual"]["hits"], cats["gradual"]["events"]],
        abrupt=[cats["abrupt"]["hits"], cats["abrupt"]["events"]],
        fa100=round(fa * 100 / neg, 4) if neg else None,
    )


def main():
    source = Path("upstream/results/switchbench_natural_v1_leaderboard")
    b = load_benchmark("upstream/results/switchbench_natural_v1_events.json", "patches")
    splits = json.load(open("folds.json"))
    strata = load_strata(source / "strata_sf.json")
    methods = {
        "OneSheet": source / "alarms/onesheet__tuned.json",
        "sheet-guard CT + geometry": source
        / "alarms/sheet-guard_ct-geometry__tuned.json",
        "sheet-guard geometry": source / "alarms/sheet-guard_geometry-only__tuned.json",
    }
    for mode, cut in json.load(open("frozen.json")).items():
        data = {}
        for p in b.patches:
            with np.load(f"pred/{p}.npz") as d:
                data[p] = alarms(b.geometry[p], d[mode], cut)
        path = Path(mode + "_alarms.json")
        path.write_text(json.dumps(data))
        methods[mode] = path
    summary = {}
    for m, path in methods.items():
        res = score(b, load_alarms(path, b, detector=m))
        assert (
            res["coverage"]["patches"] == [237, 237] and res["recall"]["events"] == 213
        )
        out = dict(
            full=summarize(res, strata, splits),
            new=summarize(res, strata, {p for p in splits if splits[p] == []}),
            ci=res["recall"]["bootstrap95"],
            fa_ci=res["false_alarms"]["bootstrap95"],
        )
        print(m, out, flush=True)
        summary[m] = out
        if m in ("baseline", "forest", "ct"):
            Path(m + "_score.json").write_text(json.dumps(res))
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
