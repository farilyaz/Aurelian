"""Plan two equal trials from observed rates. No cloud or GPU operations."""

import argparse, math, json


def estimate(rate, hours, speed, crops, budget=5, reserve=1):
    if (
        not all(
            math.isfinite(x) and x > 0
            for x in [rate, hours, speed, crops, budget, reserve]
        )
        or budget <= reserve
        or hours > 10
    ):
        raise ValueError("invalid budget or measurement")
    total = math.floor(min(hours, (budget - reserve) / rate) * 60)
    if total < 90:
        raise ValueError("insufficient time for two trials and evaluation")
    # Reserve first 15 min and last 45 min. Account for validation, checkpoint IO and variance.
    minutes = (total - 60) // 2
    steps = math.floor(0.75 * minutes * 60 * speed)
    if steps < crops:
        raise ValueError("cannot cover the training set at measured speed")
    return dict(
        paid_minutes=total,
        estimated_compute_usd=round(total * rate / 60, 4),
        reserve_usd=reserve,
        minutes_each=minutes,
        steps_each=steps,
        full_passes=steps // crops,
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    for name in ["rate", "hours", "speed", "crops"]:
        c.add_argument(
            "--" + name, type=int if name == "crops" else float, required=True
        )
    print(json.dumps(estimate(**vars(c.parse_args())), indent=2))
