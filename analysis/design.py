"""Run python design.py PATH_TO_CACHE. See audit.py for data and required packages.
RMSE conditional on observed attempts, averaged across random run partitions.
Do not interpret the errors as generalization beyond a finite benchmark.
"""

import numpy as np
from audit import fixed, jaccard, masks, meta, read, words, write


def greedy(text, repetitions=100):
    size = len(text)
    sims = np.array([[jaccard(x, y) for y in text] for x in text])
    pairs = []
    for seed in range(repetitions):
        remaining = np.random.default_rng(seed).permutation(size)
        block = []
        while len(remaining):
            item = remaining[-1]
            other = np.argmax(sims[item, remaining[:-1]])
            block.append((item, remaining[other]))
            remaining = np.delete(remaining[:-1], other)
        pairs.append(block)
    return np.array(pairs)


def equal_quota(v, group):
    # Half of every stratum by simple random sampling, stratum sizes must be even.
    total = 0
    for level in sorted(set(group)):
        x = v[group == level]
        assert len(x) % 2 == 0
        total += len(x) * x.var(ddof=1) / len(v) ** 2
    return total


def all_designs(record, bank, topic, pairs):
    n = len(bank)
    G = bank[:, :, 0].mean(-1) - bank[:, :, 1].mean(-1)
    g = G.ravel()
    v = bank.var(axis=-1, ddof=1).sum(axis=-1).mean() / 16
    noise = v / (2 * n)
    random, parent = fixed(G)
    strat_topic = equal_quota(g, topic)
    strat_version = equal_quota(g, np.tile([0, 1], n)) if n % 2 == 0 else np.nan
    pair_var = np.var(g[pairs], axis=-1).mean(axis=-1) / n
    percentiles = 100 * np.sqrt(np.quantile(pair_var, [0, 0.5, 1]) + 5 * noise)
    lex_rmse = 100 * np.sqrt(pair_var.mean() + 5 * noise)

    def score(variance):
        return 100 * np.sqrt(variance + 5 * noise)

    # N=2n. Average across independent random disjoint sets of 4 and 8 runs on all items.
    # Conditional on 16 observed attempts, variance of difference of disjoint means
    # per item is sample_variance*(1/4 + 1/8), summed across two models.
    broad = 100 * np.sqrt(6 * noise)
    matched = (pairs[:, :, 0] // 2 == pairs[:, :, 1] // 2).sum(axis=1)
    record.update(
        random=score(random),
        paired=score(parent),
        topic=score(strat_topic),
        version=score(strat_version),
        lex_rmse=lex_rmse,
        lex_min=percentiles[0],
        lex_median=percentiles[1],
        lex_max=percentiles[2],
        matches_min=matched.min(),
        matches_mean=matched.mean(),
        matches_max=matched.max(),
        full_bank=broad,
        gain_paired_over_lex=100 * (1 - score(parent) / lex_rmse),
        gain_full_over_paired=100 * (1 - broad / score(parent)),
    )
    return record


def check_full(bank):
    rng = np.random.default_rng(42)
    success = bank.sum(axis=-1).astype(int)
    sq = []
    for _ in range(50):
        a = rng.hypergeometric(success, 16 - success, 4, size=(200,) + success.shape)
        rest = success - a
        b = rng.hypergeometric(rest, 12 - rest, 8)
        d = a / 4 - b / 8
        sq.extend((d[:, :, :, 0] - d[:, :, :, 1]).mean(axis=(1, 2)) ** 2)
    return 100 * np.sqrt(np.mean(sq))


if __name__ == "__main__":
    outcomes = []
    data = {
        pair: np.stack(
            [
                read("s1_" + which + "_" + pair)[:, :, :, 0]
                for which in ["qmath", "qwen7b"]
            ],
            axis=2,
        )
        for pair in ["base", "rl"]
    }
    for mask in ["all", "consistent", "strict", "test"]:
        keep = masks[mask]
        topics = np.array([group[0]["type"] for group in meta])[keep].repeat(2)
        for j, key in [(1, "OS"), (2, "OH")]:
            text = [x[k] for x, use in zip(words, keep) if use for k in (0, j)]
            pairs = greedy(text)
            for pair, x in data.items():
                bank = x[keep][:, [0, j]]
                row = all_designs(
                    {"pair": pair, "bank": key, "subset": mask, "n": len(bank)},
                    bank,
                    topics,
                    pairs,
                )
                outcomes.append(row)
                if mask == "all":
                    mc = check_full(bank)
                    assert np.isclose(mc, row["full_bank"], rtol=0.04)
                    print(pair, key, mc, row["full_bank"])
    write("design.csv", outcomes)
