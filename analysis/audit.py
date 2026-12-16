"""Independent audit of MATH-Perturb results from Li's v1.0 supplement.
Run: python audit.py PATH_TO_CACHE. Cache has eval.jsonl, li.zip. Requires NumPy.
Produces aggregate CSV files beside this script. Does not connect to any service.
"""

import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cache"
for f, digest in [
    ("li.zip", "095a4f72657246e0be49bb68b1f3c883e53bd5443f418a4a99207c6c812bb38e"),
    ("eval.jsonl", "bb67f5848d0fff6c3943893b785d754969c9b728634a79ab33c3940c7760d028"),
]:
    assert hashlib.sha256((cache / f).read_bytes()).hexdigest() == digest


def write(name, rows):
    with (HERE / "results" / name).open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def boot(x, seed=8201):
    rng = np.random.default_rng(seed)
    q = np.quantile(rng.choice(x, (10000, len(x))).mean(axis=1), [0.025, 0.975])
    return np.array([np.mean(x), *q])


by_version = {}
with (cache / "eval.jsonl").open(encoding="utf8") as f:
    for r in map(json.loads, f):
        if r["set"].startswith("math_p"):
            version, id_ = r["id"].split("-")
            assert int(id_) not in by_version.setdefault(version, {})
            by_version[version][int(id_)] = r
ids = sorted(set.intersection(*(set(d) for d in by_version.values())))
assert len(ids) == 278
meta = [[by_version[v][i] for v in ["porig", "psimple", "phard"]] for i in ids]
consistent = np.array(
    [
        all(
            o["problem"] == m["orig_problem"] and o["answer"] == m["orig_answer"]
            for m in (s, h)
        )
        for o, s, h in meta
    ]
)
print("ambiguous ids", np.array(ids)[~consistent])
test = np.array([o["orig_split"] == "test" for o, s, h in meta])
strict = np.array(
    [
        min(o["match_score"], s["match_score"], h["match_score"]) >= 90
        for o, s, h in meta
    ]
)
no_asy = np.array(
    [all("[asy]" not in x["problem"].lower() for x in group) for group in meta]
)


def tokens(doc):
    return set(re.findall(r"[a-z]+|[0-9]+|[^a-z0-9\s]", doc["problem"].lower()))


def jaccard(a, b):
    return len(a & b) / len(a | b)


words = [[tokens(x) for x in group] for group in meta]
close = np.array([abs(jaccard(a, b) - jaccard(a, c)) <= 0.05 for a, b, c in words])
masks = {
    "all": np.ones(len(ids), bool),
    "consistent": consistent,
    "strict": strict & consistent,
    "test": test,
    "train": ~test,
    "no_asy": no_asy,
    "consistent_test": consistent & test,
    "similar_text": close,
}
idx = {x["id"]: (i, j) for i, group in enumerate(meta) for j, x in enumerate(group)}


def read(prefix):
    table = np.full((278, 3, 16, 4), np.nan)
    name = "fresh_supplement/code/results/samples/" + prefix + ".jsonl"
    labels = set()
    with zipfile.ZipFile(cache / "li.zip") as archive, archive.open(name) as f:
        for record in map(json.loads, f):
            if record["id"] not in idx:
                continue
            i, j = idx[record["id"]]
            assert (
                record["set"] == meta[i][j]["set"]
                and record["template"] == "qwen-boxed"
                and record["temp"] == 0.6
            )
            k = record["sample"]
            assert 0 <= k < 16 and np.isnan(table[i, j, k, 0])
            labels.add(record["model"])
            table[i, j, k, :] = [
                record[key]
                for key in ("correct", "correct_srl", "truncated", "n_tokens")
            ]
    assert np.isfinite(table).all() and len(labels) == 1
    print(
        prefix,
        labels,
        table[:, :, :, 0].mean(axis=(0, 2)),
        table[:, :, :, 2].mean(axis=(0, 2)),
    )
    return table


def crosscheck(bank, seed):
    # Compare exact random partition error against direct Monte Carlo draws.
    n = len(bank)
    rng = np.random.default_rng(seed)
    totals = bank.sum(axis=-1).astype(int)
    # [families, 2 questions, 2 models, 16 scores]
    samples = []
    for _ in range(50):
        u = rng.hypergeometric(totals, 16 - totals, 8, size=(200, n, 2, 2))
        d = (u[:, :, :, 0] - u[:, :, :, 1]) / 8
        v = totals - u
        ref = (v[:, :, :, 0] - v[:, :, :, 1]).mean(axis=(1, 2)) / 8
        matched = np.where(rng.random((200, n)) < 0.5, d[:, :, 0], d[:, :, 1]).mean(
            axis=1
        )
        ix = rng.random((200, 2 * n)).argpartition(n, axis=1)[:, :n]
        random = np.take_along_axis(d.reshape(200, -1), ix, axis=1).mean(axis=1)
        samples.append(np.array([random - ref, matched - ref]) ** 2)
    return 100 * np.sqrt(np.hstack(samples).mean(axis=1))


def fixed(block):
    # [families, two versions]; variance of gap for a uniformly sampled half bank or one from each pair.
    n = len(block)
    return np.array([block.var(ddof=1) / (2 * n), np.var(block, axis=1).mean() / n])


def reweighted(gaps, uncertainty):
    # Conditional on 16 observed attempts per model and item, uniformly partition each into 8+8.
    # Estimation uses 8 attempts on half the bank, reference uses other 8 on all items.
    # Weight is 3/(2n) on a selected item and 1/(2n) on the other, giving E[w^2]=5/(4n^2).
    return fixed(gaps) + 5 * uncertainty.mean() / (2 * len(gaps))


def family_sensitivity(gaps, uncertainty):
    # Treat family vectors as exchangeable draws. Preserve OS or OH pairs in every draw.
    n = len(gaps)
    r = np.random.default_rng(289).integers(n, size=(10000, n))
    mean = gaps.mean(axis=1)[r].mean(axis=1)
    random = (
        (np.square(gaps).mean(axis=1)[r].mean(axis=1) - mean**2) * 2 * n / (2 * n - 1)
    )
    paired = 2 * gaps.var(axis=1)[r].mean(axis=1)
    noise = 5 * uncertainty.mean(axis=1)[r].mean(axis=1)
    gain = 100 * (1 - np.sqrt((paired + noise) / (random + noise)))
    return np.quantile(gain, [0.025, 0.975])


def audit(pair, a, b, check=False):
    for name, keep in masks.items():
        x, y = a[keep, :, :, 0], b[keep, :, :, 0]
        n = len(x)
        delta = (x - y).mean(axis=2)
        # Exact unbiased square of probability differences for independent Bernoulli attempts.
        u = (x.mean(2) * (1 - x.mean(2)) + y.mean(2) * (1 - y.mean(2))) / 15
        D = (delta[:, 1:] - delta[:, [0]]) ** 2 - (u[:, 1:] + u[:, [0]])
        rawcontrast = D[:, 1] - D[:, 0]
        effect, lo, hi = boot(rawcontrast)
        # Contrast from off-diagonal products over all ordered trial pairs.
        # Works even if responses with a shared sample index are correlated.
        e = x - y
        h = e[:, 1:] - e[:, [0]]
        product = (h.sum(2) ** 2 - (h**2).sum(2)) / (16 * 15)
        cross = np.mean(product[:, 1] - product[:, 0])
        flips = (delta[:, 1:] * delta[:, [0]] < 0).sum(axis=0)
        ties = (delta[:, 1:] * delta[:, [0]] == 0).sum(axis=0)
        ds = np.mean(D, axis=0)
        contrasts.append(
            {
                "pair": pair,
                "subset": name,
                "n": n,
                "simple_flip": flips[0],
                "hard_flip": flips[1],
                "simple_tie": ties[0],
                "hard_tie": ties[1],
                "OS": ds[0],
                "OH": ds[1],
                "contrast": effect,
                "lo": lo,
                "hi": hi,
                "offdiagonal": cross,
            }
        )
        for j, title in [(1, "OS"), (2, "OH")]:
            g = delta[:, [0, j]]
            v = u[:, [0, j]]
            bank = np.stack([x, y], axis=2)[:, [0, j]]
            h1, h2 = [
                (chunk[:, :, 0] - chunk[:, :, 1]).mean(axis=2)
                for chunk in np.split(bank, 2, axis=3)
            ]
            original = 100 * np.sqrt(
                (fixed(h1) + fixed(h2)) / 2 + (h1.mean() - h2.mean()) ** 2
            )
            fresh = 100 * np.sqrt(reweighted(g, v))
            if check and name == "all":
                simulated = crosscheck(bank, 324 + j)
                print(
                    "RMSE",
                    pair,
                    title,
                    "single split",
                    original,
                    "all partitions",
                    fresh,
                    "Monte Carlo",
                    simulated,
                )
                assert np.allclose(fresh, simulated, rtol=0.04)
            ci = family_sensitivity(g, v)
            # Compare error at fixed number of generations and fixed bank across retry counts.
            # Ignore reference uncertainty here by targeting true full-bank probabilities.
            # Estimated design variance subtracts all-item measured run noise.
            # Estimating n of 2n items with R independent trials adds (16/R)*mean(v)/n.
            variants = {}
            for attempts in (1, 3, 8, 16):
                estimated = fixed(g) - v.mean() / (2 * n) + 16 / attempts * v.mean() / n
                variants["estimated_gain_" + str(attempts)] = 100 * (
                    1 - np.sqrt(estimated[1] / estimated[0])
                )
            outcomes.append(
                dict(
                    pair=pair,
                    subset=name,
                    bank=title,
                    n=n,
                    random_single=original[0],
                    parent_single=original[1],
                    random_pooled=fresh[0],
                    parent_pooled=fresh[1],
                    gain_percent=100 * (1 - fresh[1] / fresh[0]),
                    lo=ci[0],
                    hi=ci[1],
                    **variants,
                )
            )


outcomes = []
contrasts = []
if __name__ == "__main__":
    for tag in ["base", "rl"]:
        A, B = [read("s1_" + which + "_" + tag) for which in ("qmath", "qwen7b")]
        audit(tag, A, B, True)
        # Exploratory extra checks. DeepSeek used different hardware/FP8 settings.
        C = read("s2_ds_" + tag + "_all")
        audit("qmath_vs_ds_" + tag, A, C)
        audit("qwen_vs_ds_" + tag, B, C)
    write("sensitivity.csv", outcomes)
    write("contrast.csv", contrasts)
