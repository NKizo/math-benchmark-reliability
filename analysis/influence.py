"""Descriptive stress test on disjoint groups, equal weights per item.
Run python influence.py PATH_TO_CACHE. Positive gap means A leads B.
"""

import numpy as np
from audit import ids, masks, read, write


def stress(counts):
    # counts = signed difference in total successes per group.
    total = int(counts.sum())
    if not total:
        return 0, None, None
    signed = np.sign(total) * counts
    order = np.argsort(-signed, kind="stable")
    residual = abs(total) - np.cumsum(signed[order])[:-1]

    def minimum(where):
        return int(where[0]) + 1 if len(where) else None

    return (
        int(order[0]),
        minimum(np.flatnonzero(residual <= 0)),
        minimum(np.flatnonzero(residual < 0)),
    )


def main():
    assert stress(np.array([8, -4, 2])) == (0, 1, 1)
    assert stress(np.array([-3, -1, 1])) == (0, 1, 2)
    assert stress(np.array([1, 1, 1])) == (0, None, None)
    keep = masks["consistent"]
    labels = np.array(ids)[keep]
    out = []
    for tag in ["base", "rl"]:
        a, b = [read("s1_" + name + "_" + tag)[keep] for name in ["qmath", "qwen7b"]]
        for version, j in [("OS", 1), ("OH", 2)]:
            for col, grade in enumerate(["correct", "correct_srl"]):
                gap = (a - b)[:, :, :, col][:, [0, j]]
                counts = gap.sum((1, 2)).astype(int)
                ix, neutral, flip = stress(counts)
                loo = (counts.sum() - counts) * 100 / (32 * (len(counts) - 1))
                out.append(
                    dict(
                        pair=tag,
                        bank=version,
                        grade=grade,
                        original_gap_pp=100 * gap.mean(),
                        min_after_one_pp=loo.min(),
                        max_after_one_pp=loo.max(),
                        top_aligned_parent=labels[ix],
                        min_remove_for_tie_or_flip=neutral,
                        min_remove_for_flip=flip,
                    )
                )
    write("influence.csv", out)


if __name__ == "__main__":
    main()
