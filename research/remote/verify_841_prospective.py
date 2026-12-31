"""Verify a completed frozen spatial protocol against its saved pilot arrays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "pilot", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--amendment", type=Path)
    a = p.parse_args()
    protocol = json.loads(a.protocol.read_text())
    report = json.loads((a.pilot / "report.json").read_text())
    assert report["protocol_sha256"] == sha256(a.protocol.read_bytes()).hexdigest()
    assert report["candidate_sha256"] == protocol["candidate_sha256"]
    assert report["mask_role"] == protocol["mask"]
    if report.get("transport_resume"):
        assert a.amendment and a.amendment.is_file()
        assert report["current_attempt_cap_mib"] == 128
        assert report["cumulative_transfer_bound_mib"] == 384
        assert report["bytes"] <= 128 * 2**20
    else:
        assert report["bytes"] <= protocol["transfer_cap_mib"] * 2**20
    assert len(report["tiles"]) <= protocol["max_accepted_crops"]
    assert report["sampling"] == dict(seed=protocol["seed"], max_candidate_cells=protocol["max_candidate_cells"],
                                      max_accepted_crops=protocol["max_accepted_crops"])
    excluded = list(protocol["excluded_native_origins_yx"])
    separation = 512 + 2 * protocol["exclusion_margin_native_pixels"]
    ledger, labels, weights = [], [], []
    scores = {"context": [], "texture": []}
    for i, meta in enumerate(report["tiles"], 1):
        y, x = meta["origin_native_yx"]
        assert all(abs(y-py) >= separation or abs(x-px) >= separation for py,px in excluded)
        excluded.append([y, x])
        path = a.pilot / f"tile-{i:02}.npz"
        with np.load(path, allow_pickle=False) as d:
            known, label = d["known"], d["label"]
            assert known.shape == label.shape == (128, 128)
            assert int((known & label).sum()) == meta["ink"]
            assert int((known & ~label).sum()) == meta["blank"]
            labels.append(label[known])
            weights.append(np.full(int(known.sum()), 1 / known.sum()))
            for key in scores:
                assert d[key].shape == known.shape
                assert np.isfinite(d[key][known]).all()
                scores[key].append(d[key][known])
            ledger.append(dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                known_sha256=sha256(known.tobytes()).hexdigest(),
                label_sha256=sha256(label.tobytes()).hexdigest(),
                origin_native_yx=[y, x]))
    delta = None
    recomputed = {}
    if labels:
        truth = np.concatenate(labels)
        if truth.any() and not truth.all():
            for key, parts in scores.items():
                value = float(average_precision_score(truth, np.concatenate(parts), sample_weight=np.concatenate(weights)))
                assert abs(value-report["metrics"]["metrics"][key]["balanced_ap"]) < 1e-12
                recomputed[key] = value
            delta = recomputed["context"] - recomputed["texture"]
    output = dict(protocol_sha256=report["protocol_sha256"], spatial_and_budget_checks="passed",
                  amendment_sha256=sha256(a.amendment.read_bytes()).hexdigest() if a.amendment else None,
                  transfer_bound_mib=report.get("cumulative_transfer_bound_mib", protocol["transfer_cap_mib"]),
                  recomputed_balanced_ap=recomputed, primary_delta=delta, artifact_ledger=ledger)
    a.output.write_text(json.dumps(output, indent=2)+"\n")
    print("PROSPECTIVE_VERIFIED", len(ledger), recomputed, delta)


if __name__ == "__main__":
    main()
