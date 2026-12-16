"""Check how estimates change if attempt indices stay aligned across all questions."""

from itertools import combinations

import numpy as np
from audit import ids, masks, read, write


def estimate(x):
    # x is [pair, version, run]. Within each run take A minus B.
    n = len(x)
    m = 2 * n
    g = x.mean(axis=-1)
    run_means = x.mean(axis=(0, 1))
    mean_var = run_means.var(ddof=1) / 16
    offset = 4 * mean_var
    item_var = x.var(axis=-1, ddof=1).mean() / 16
    diffs = x[:, 0] - x[:, 1]
    between = g.var(ddof=1) / m + (item_var - mean_var) / (m - 1)
    paired = ((g[:, 0] - g[:, 1]) ** 2 + diffs.var(axis=1, ddof=1) / 16).sum() / m**2
    return np.sqrt([offset + between, offset + paired, 6 * mean_var]) * 100


def direct(x):
    # Enumerate all C(16,8) index splits to test the first two closed forms.
    w = np.zeros((12870, 16))
    w[np.arange(len(w))[:, None], list(combinations(range(16), 8))] = 1 / 8
    q = w @ x.reshape(-1, 16).T
    offset = (2 * (q.mean(1) - x.mean())) ** 2
    r = q.var(axis=1, ddof=1) / q.shape[1]
    p = ((q[:, ::2] - q[:, 1::2]) ** 2).sum(axis=1) / q.shape[1] ** 2
    return 100 * np.sqrt([(offset + r).mean(), (offset + p).mean()])


def main():
    rows = []
    for pair in ["base", "rl"]:
        a, b = [read("s1_" + key + "_" + pair) for key in ["qmath", "qwen7b"]]
        # Named flags are illustrative exclusions, not a fully validated clean set.
        flags = masks["consistent"] & ~np.isin(ids, [5, 18, 513, 794, 2683])
        for j, bank in [(1, "OS"), (2, "OH")]:
            for label, mask in [
                ("metadata", masks["consistent"]),
                ("flagged_removed", flags),
                ("strict", masks["strict"]),
            ]:
                for col, grade in enumerate(["correct", "correct_srl"]):
                    data = np.stack(
                        [
                            a[mask][:, [0, j]][:, :, :, col],
                            b[mask][:, [0, j]][:, :, :, col],
                        ],
                        axis=2,
                    )
                    x = data[:, :, 0] - data[:, :, 1]
                    assert x.shape == (int(mask.sum()), 2, 16)
                    aligned = estimate(x)
                    if label == "metadata" and col == 0:
                        assert np.allclose(direct(x), aligned[:2])
                    g = x.mean(-1)
                    fixed = np.array(
                        [g.var(ddof=1) / g.size, g.var(axis=1).mean() / len(g)]
                    )
                    v = data.var(axis=3, ddof=1).sum(axis=2).mean() / 16 / g.size
                    independent = 100 * np.sqrt(
                        [fixed[0] + 5 * v, fixed[1] + 5 * v, 6 * v]
                    )
                    rows.append(
                        dict(
                            pair=pair,
                            bank=bank,
                            subset=label,
                            grade=grade,
                            n=len(g),
                            aligned_random=aligned[0],
                            aligned_pair=aligned[1],
                            aligned_broad=aligned[2],
                            split_random=independent[0],
                            split_pair=independent[1],
                            split_broad=independent[2],
                            fixed_random=100 * np.sqrt(fixed[0]),
                            fixed_pair=100 * np.sqrt(fixed[1]),
                        )
                    )
    write("alignment.csv", rows)


if __name__ == "__main__":
    main()
