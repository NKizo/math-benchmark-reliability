"""Secondary analysis of the Fresh originals from Li (2026), release v1.0.
Run with python cross_problem.py [directory containing li.zip].
The proposed links are experimental and have not undergone expert validation.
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
MATCHES = np.array([[[0, 1], [2, 3]], [[0, 2], [1, 3]], [[0, 3], [1, 2]]])
DIGEST = "095a4f72657246e0be49bb68b1f3c883e53bd5443f418a4a99207c6c812bb38e"


def tokens(text):
    return set(re.findall(r"[a-z]+|[0-9]+|[^a-z0-9\s]", text.lower()))


def lexical(texts):
    words = [tokens(t) for t in texts]
    score = [
        sum(len(words[i] & words[j]) / len(words[i] | words[j]) for i, j in pairs)
        for pairs in MATCHES
    ]
    # Average the errors of tied matchings instead of favoring the tagged one.
    best = np.isclose(score, np.max(score), rtol=0, atol=1e-12)
    return best / best.sum(), score


def read_scores(z, name, keys):
    samples = np.full((len(keys), 16, 2), np.nan)
    index = {k: i for i, k in enumerate(keys)}
    info = set()
    with z.open(
        "fresh_supplement/code/results/samples/fr_" + name + ".jsonl"
    ) as stream:
        for x in map(json.loads, stream):
            if x["id"] not in index:
                continue
            i = index[x["id"]]
            s = x["sample"]
            assert (
                x["set"] == "fresh_orig"
                and x["temp"] == 0.6
                and 0 <= s < 16
                and np.isnan(samples[i, s, 0])
            )
            info.add((x["model"], x["template"]))
            samples[i, s] = [x["correct"], x["correct_srl"]]
    assert len(info) == 1 and np.isfinite(samples).all()
    return samples, info.pop()


def compare(a, b, weights):
    # The target is the uniformly weighted gap over all 4K items.
    k = len(weights)
    gap = (a - b).mean(axis=1).reshape(k, 4)
    v = (a.var(axis=1, ddof=1) + b.var(axis=1, ddof=1)) / 16
    differences = gap[:, MATCHES[:, :, 0]] - gap[:, MATCHES[:, :, 1]]
    # Within each block, pick one of each pair. The block estimate is
    # their mean. Its variance is the sum of two squared differences / 16.
    variance = np.square(differences).sum(axis=2) / 16
    # Equal weight on all three matchings selects any two of four uniformly.
    within = variance.mean(1)
    assert np.allclose(within, gap.var(1, ddof=1) / 4)
    method = variance[:, 0]
    text = (variance * weights).sum(1)
    per_block = np.column_stack([within, text, method])
    # Exact expected MSE for independent random 8/8 trial splits per item/model.
    pooled = per_block.mean(0) / k + 5 * v.mean() / (4 * k)
    # Sensitivity to treating the selected four-item blocks as exchangeable.
    boot = np.random.default_rng(20261216).integers(k, size=(20000, k))
    by_block = per_block + 5 * v.reshape(k, 4).mean(1, keepdims=True) / 4
    rmse = 100 * np.sqrt(by_block[boot].mean(1) / k)
    lo, hi = np.quantile(rmse[:, 2] - rmse[:, 1], [0.025, 0.975])
    scores = 100 * np.sqrt(pooled)
    return dict(
        gap_pp=100 * gap.mean(),
        uniform_within_pp=scores[0],
        text_pp=scores[1],
        method_pp=scores[2],
        diff_pp=scores[2] - scores[1],
        low_pp=lo,
        high_pp=hi,
        all_four_tries_pp=100 * np.sqrt(6 * v.mean() / (4 * k)),
    )


def write(filename, lines):
    with (HERE / "results" / filename).open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=lines[0].keys())
        w.writeheader()
        w.writerows(lines)


def run(cache):
    archive = cache / "li.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == DIGEST
    with zipfile.ZipFile(archive) as z:
        with z.open("fresh_supplement/code/data/eval_sets_fresh.jsonl") as stream:
            meta = {
                x["id"]: x for x in map(json.loads, stream) if x["set"] == "fresh_orig"
            }
        with (HERE / "data" / "links.csv").open(encoding="utf-8") as f:
            links = list(csv.DictReader(f))
        keys = []
        weights = []
        audit = []
        for row in links:
            ids = ["forig-" + row[c].zfill(3) for c in "abcd"]
            items = [meta[i] for i in ids]
            assert len({(x["subject"], x["level"]) for x in items}) == 1
            w, s = lexical([x["problem"] for x in items])
            keys.extend(ids)
            weights.append(w)
            audit.append(
                dict(
                    block_start=ids[0],
                    subject=items[0]["subject"],
                    level=items[0]["level"],
                    same_pairing_weight=w[0],
                    tagged_similarity=s[0] / 2,
                    best_similarity=max(s) / 2,
                )
            )
        assert len(keys) == len(set(keys)) == 68
        print(
            "Text matched the proposed method pairing in",
            sum(w[0] for w in weights),
            "of",
            len(links),
            "blocks.",
        )
        write("link_audit.csv", audit)
        labels = ["qmath", "qwen7b", "ds", "llama", "oat", "orz"]
        data = {
            model + "_" + v: read_scores(z, model + "_" + v, keys)
            for model in labels
            for v in ("base", "rl")
        }
    comparisons = [("qmath_base", "qwen7b_base"), ("qmath_rl", "qwen7b_rl")] + [
        (x + "_rl", x + "_base") for x in labels
    ]
    rows = []
    for name1, name2 in comparisons:
        a, ai = data[name1]
        b, bi = data[name2]
        assert ai[1] == bi[1]
        for j, grade in enumerate(("correct", "correct_srl")):
            result = compare(a[:, :, j], b[:, :, j], np.array(weights))
            rows.append(dict(A=ai[0], B=bi[0], template=ai[1], grade=grade, **result))
            if not j:
                print(name1, name2, np.round(list(result.values()), 4))
    write("cross_problem.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cache")
