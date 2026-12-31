"""CPU feasibility test on the existing v0 cache. Evaluate only the separate 85 patches."""

import sys, json
from pathlib import Path
import torch, numpy as np
from model import Net, loss

sys.path[:0] = [".", "upstream"]
from detector import alarms, training
from evaluate import load_benchmark, load_strata, score, summarize
from tools.switchbench_kit import from_xyz

torch.set_num_threads(2)
torch.manual_seed(125)
rng = np.random.default_rng(125)
root = Path("upstream/results")
folds = json.loads(Path("folds.json").read_text())


def grid(p, x):
    k = np.isfinite(x).all(-1)
    with np.load("profiles/" + p + ".npz") as z:
        c = z["ct"].astype("f4")
    with np.load("cache/" + p + ".npz") as z:
        g = z["f"][:, [0, 9, 39]]
    a = np.zeros((*k.shape, 21), "f4")
    a[k] = np.column_stack(
        [
            (c - c.mean(1, keepdims=True)) / (1 + c.std(1, keepdims=True)),
            g / [0.1, 5, 10],
            np.ones(len(g)),
        ]
    )
    return torch.from_numpy(a).permute(2, 0, 1)


def crops(b):
    data = [[], []]
    for p in b.patches:
        x = b.geometry[p]
        labels = training(x, b.events[p], b.negatives[p])
        y = np.full(x.shape[:2], -1, "f4")
        y[np.isfinite(x).all(-1)] = labels
        a = torch.nn.functional.pad(grid(p, x), (16, 16, 16, 16))
        y = np.pad(y, 16, constant_values=-1)
        for i in (0, 1):
            ids = np.argwhere(y == i)
            for r, c in ids[rng.choice(len(ids), min(20, len(ids)), replace=False)]:
                s = np.s_[r - 16 : r + 16, c - 16 : c + 16]
                data[i].append((folds[p], a[:, s[0], s[1]].clone(), torch.tensor(y[s])))
    return data


def train(data, exclude):
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    pool = [[v for v in cls if v[0] != exclude] for cls in data]
    for step in range(110):
        batch = [cls[rng.integers(len(cls))] for cls in pool for _ in range(4)]
        x, y = [torch.stack(a) for a in list(zip(*batch))[1:]]
        opt.zero_grad()
        val = loss(*net(x), y, pos_weight=2)
        val.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, p, x):
    a = grid(p, x)
    out = np.zeros(x.shape[:2], dtype="f4")
    for i in range(0, len(out), 96):
        for j in range(0, out.shape[1], 96):
            r, c = max(0, i - 16), max(0, j - 16)
            tile = a[:, r : i + 112, c : j + 112]
            if not tile[-1].any():
                continue
            out[i : i + 96, j : j + 96] = (
                net(tile[None])[0][0, i - r : i - r + 96, j - c : j - c + 96]
                .sigmoid()
                .numpy()
            )
    return out[np.isfinite(x).all(-1)]


def main():
    b = load_benchmark(root / "switchbench_natural_v0_events.json", "patches")
    data = crops(b)
    print("crops", list(map(len, data)), flush=True)
    oof = {}
    for i in range(5):
        net = train(data, i)
        for p in b.patches:
            if folds[p] == i:
                oof[p] = predict(net, p, b.geometry[p])
        print("fold", i, len(oof), flush=True)
    options = []
    for t in range(10, 101, 2):
        a = {p: alarms(b.geometry[p], oof[p], t / 100) for p in b.patches}
        res = score(b, from_xyz(b, a), bootstrap=10)
        fa = res["false_alarms"]["per_100mm"]
        if fa <= 0.36:
            options.append((res["recall"]["hits"], -fa, t))
    best = max(options)
    print("v0", best, flush=True)
    net = train(data, None)
    test = load_benchmark(root / "switchbench_natural_v1_events.json", "patches")
    eligible = {p for p in test.patches if folds[p] == []}
    assert len(eligible) == 85
    a = {
        p: alarms(test.geometry[p], predict(net, p, test.geometry[p]), best[2] / 100)
        if p in eligible
        else []
        for p in test.patches
    }
    s = load_strata(root / "switchbench_natural_v1_leaderboard/strata_sf.json")
    print(
        "separate", summarize(score(test, from_xyz(test, a), bootstrap=10), s, eligible)
    )


if __name__ == "__main__":
    main()
