"""Audit MATH-Perturb metadata and reconstruct run-index sensitivity.
Python 3.13 + NumPy. Point the first argument to the four-file pilot data cache.
The optional --crosscheck reads an additional public reconstruction online. No external Python code is imported or run.
"""

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

cache = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / "cache"
)
files = {
    "li.zip": "095a4f72657246e0be49bb68b1f3c883e53bd5443f418a4a99207c6c812bb38e",
    "eval.jsonl": "bb67f5848d0fff6c3943893b785d754969c9b728634a79ab33c3940c7760d028",
    "simple.jsonl": "2130821d4235dc1f5d962bee7f84a096651bf98fcb17b6dcfd3d0a48875ba5bb",
    "hard.jsonl": "418ca51e02f3b639a919dda72b5201ce35ac6c6d7d31c3231735beb4ea012dd7",
}
for file, fingerprint in files.items():
    assert hashlib.sha256((cache / file).read_bytes()).hexdigest() == fingerprint
meta = {
    x["id"]: x
    for x in map(json.loads, (cache / "eval.jsonl").read_bytes().splitlines())
    if x["set"].startswith("math_p_")
}
ids = sorted(int(k.split("-")[1]) for k in meta if k.startswith("porig-"))
versions = ["orig", "simple", "hard"]


def item(i, v="orig"):
    return meta[f"p{v}-{i}"]


for v in versions[1:]:
    raw = list(map(json.loads, (cache / f"{v}.jsonl").read_bytes().splitlines()))
    assert len(set(q["problem_id"] for q in raw)) == len(raw) == 279
    for q in raw:
        x = item(q["problem_id"], v)
        assert [x[k] for k in ("problem", "answer", "type", "orig_split")] == [
            q["problem"],
            str(q["answer"]),
            q["type"],
            q["original_split"],
        ]
    print(v, "unmatched", set(q["problem_id"] for q in raw) - set(ids))
    print(
        v,
        "inherited links",
        [i for i in ids if item(i, v).get("orig_via") == "sibling"],
    )
    print(
        v,
        "conflicting separately inferred originals",
        [i for i in ids if item(i, v)["orig_problem"] != item(i)["problem"]],
    )
print(
    "max of O/S and O/H fuzzy match scores, median",
    np.median([item(i)["match_score"] for i in ids]),
)
print(
    "both scores >=90",
    sum(min(item(i, v)["match_score"] for v in versions[1:]) >= 90 for i in ids),
)


def get(url):
    return json.loads(urllib.request.urlopen(url, timeout=30).read())


with zipfile.ZipFile(cache / "li.zip") as archive:
    assert (
        archive.read("fresh_supplement/code/data/eval_sets.jsonl")
        == (cache / "eval.jsonl").read_bytes()
    )
    hits = json.loads(archive.read("fresh_supplement/code/data/simplerl/overlap.json"))[
        "simplelr_qwen_level3to5"
    ]["hits"]
    for split in ["train", "test"]:
        orig = [item(i)["id"] for i in ids if item(i)["orig_split"] == split]
        print(
            split,
            len(orig),
            "score >=90",
            sum(k in hits for k in orig),
            "score 100 rounded",
            sum(k in hits and hits[k][1] == 100 for k in orig),
        )

if "--crosscheck" in sys.argv:
    alt = {}
    for s in ("train", "test"):
        for start in [0, 100]:
            page = get(
                f"https://datasets-server.huggingface.co/rows?dataset=adriansanz%2Fmath-perturb-complete&config=default&split={s}&offset={start}&length=100"
            )
            for x in page["rows"]:
                alt[x["row"]["problem_id"]] = x["row"]
    assert len(alt) == 279
    for v in versions[1:]:
        assert all(
            alt[i]["problem_perturbed_" + v].strip() == item(i, v)["problem"].strip()
            for i in alt
        )
    print(
        "cross-source original disagreement",
        [
            i
            for i in ids
            if any(
                alt[i][k + "_original"].strip() != item(i)[k].strip()
                for k in ["answer", "problem"]
            )
        ],
    )


def extract(z, name):
    ix = {
        f"p{v}-{i}": (j, k) for j, i in enumerate(ids) for k, v in enumerate(versions)
    }
    scores = np.full((len(ids), 3, 16), np.nan)
    texts, grade_delta, truncated, tokens = np.zeros((4, 3), int)
    prefix = {}
    with z.open(f"fresh_supplement/code/results/samples/s1_{name}.jsonl") as f:
        for line in f:
            x = json.loads(line)
            if x["id"] not in ix:
                continue
            j, k = ix[x["id"]]
            t = x["sample"]
            assert (
                x["revision"] is None
                and x["template"] == "qwen-boxed"
                and x["temp"] == 0.6
            )
            assert np.isnan(scores[j, k, t])
            scores[j, k, t] = x["correct"]
            texts[k] += "response" in x
            grade_delta[k] += x["correct"] != x["correct_srl"]
            truncated[k] += x["truncated"]
            tokens[k] += x["n_tokens"]
            if "response" in x:
                prefix[j, k, t] = x["response"][:30]
    assert np.isfinite(scores).all()
    print(
        name,
        "raw text",
        texts,
        "grade changes",
        grade_delta,
        "truncated",
        truncated,
        "tokens",
        tokens,
    )

    def prefix_match(shift):
        return np.mean(
            [
                prefix[j, 1, t] == prefix[j, 2, (t + shift) % 16]
                for j in range(len(ids))
                for t in range(16)
            ]
        )

    print(
        "same S/H first 30 characters. Aligned index vs +1",
        prefix_match(0),
        prefix_match(1),
    )
    e = scores - scores.mean(axis=2, keepdims=True)
    print(
        "O/S pooled residual correlation",
        np.corrcoef(e[:, 0].ravel(), e[:, 1].ravel())[0, 1],
    )
    return scores


# Illustrative checks, not a random sample of labels.
assert [6 * 10 - 4 * 6, 7 * 10 - 5 * 6, 7 * 10 * 10 * 8 - 5 * 6 * 8 * 4] == [
    int(item(2683, v)["answer"]) for v in versions
]
assert (-9261 // 1000) - (-21 // 10) ** 3 == 17 and item(18, "hard")[
    "answer"
] == "5^{2/3}"

with zipfile.ZipFile(cache / "li.zip") as archive:
    for label in ("base", "rl"):
        scores = [extract(archive, name + "_" + label) for name in ("qmath", "qwen7b")]
        g = scores[0] - scores[1]
        delta = g[:, 1:] - g[:, 0:1]
        paired = delta.mean(-1) ** 2 - delta.var(-1, ddof=1) / 16
        # Sensitivity sets chosen post hoc. Grouping cases does not imply each is erroneous.
        mask = np.array([i not in {5, 18, 513, 736, 794, 2665, 2683} for i in ids])
        conservative = (
            np.array(
                [
                    min(item(i, v)["match_score"] for v in versions[1:]) >= 90
                    for i in ids
                ]
            )
            & mask
        )
        for tag, subset in [
            ("all", np.ones(len(ids), bool)),
            ("omit_examples", mask),
            ("both90_without_examples", conservative),
        ]:
            p = paired[subset].mean(axis=0)
            print(label, tag, sum(subset), "OS OH", p, "contrast", p[1] - p[0])
