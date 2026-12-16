"""Pairwise order sensitivity conditional on 16 archived attempts per model and item.
Run python order.py PATH_TO_CACHE. Ties are reported separately.
"""

import numpy as np
from audit import masks, read, write


def metric(model_pair, bank_name, data, refit, seed, batches=100, size=200):
    rng = np.random.default_rng(seed)
    n = len(data)
    # Shape [families, 2 questions, 2 models, 16 scores].
    successes = data.sum(axis=-1).astype(int)
    scores = []
    ref = []
    for _ in range(batches):
        f = rng.hypergeometric(
            successes, 16 - successes, 4, size=(size,) + successes.shape
        )
        left = successes - f
        h = f + rng.hypergeometric(left, 12 - left, 4)
        remain = successes - h
        ref.append((remain[:, :, :, 0] - remain[:, :, :, 1]).sum(axis=(1, 2)))
        gap = h[:, :, :, 0] - h[:, :, :, 1]
        r = rng.random((size, 2 * n)).argpartition(n, axis=1)[:, :n]
        random = np.take_along_axis(gap.reshape(size, 2 * n), r, axis=1).sum(axis=1)
        family = np.where(rng.random((size, n)) < 0.5, gap[:, :, 0], gap[:, :, 1]).sum(
            axis=1
        )
        all_items = (f[:, :, :, 0] - f[:, :, :, 1]).sum(axis=(1, 2))
        scores.append([random, family, all_items])
    ref = np.hstack(ref)
    data = np.hstack(scores)
    wrong = data * ref < 0
    ties = data * ref == 0
    for ix, key in enumerate(["uniform", "family", "all"]):
        difference = wrong[0].astype(int) - wrong[ix].astype(int)
        yield {
            "pair": model_pair,
            "bank": bank_name,
            "subset": refit,
            "method": key,
            "n": n,
            "simulations": len(ref),
            "reference_negative": (ref < 0).mean(),
            "reference_tie": (ref == 0).mean(),
            "estimated_negative": (data[ix] < 0).mean(),
            "estimated_tie": (data[ix] == 0).mean(),
            "disagree": wrong[ix].mean(),
            "either_tie": ties[ix].mean(),
            "same": 1 - wrong[ix].mean() - ties[ix].mean(),
            "reduction_pp": 100 * difference.mean(),
            "reduction_mc_se_pp": 100 * difference.std(ddof=1) / np.sqrt(len(ref)),
            "rmse_pp": 100 * np.sqrt(np.mean(((data[ix] - ref / 2) / (8 * n)) ** 2)),
        }


if __name__ == "__main__":
    rows = []
    for ix, pair in enumerate(["base", "rl"]):
        data = np.stack(
            [
                read("s1_" + which + "_" + pair)[:, :, :, 0]
                for which in ["qmath", "qwen7b"]
            ],
            axis=2,
        )
        for j, key in [(1, "OS"), (2, "OH")]:
            for subset in ["consistent", "all"]:
                bank = data[masks[subset]][:, [0, j]]
                rows.extend(metric(pair, key, bank, subset, 937981 + 10 * ix + j))
                write("order.csv", rows)
