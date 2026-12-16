"""Optional frozen contextual text baseline. No model is trained."""

import csv
import hashlib
import json
import zipfile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from audit import HERE, cache, masks, meta, read, write
from cross_problem import MATCHES, compare, read_scores
from tokenizers import Tokenizer


def get(suffix, digest):
    url = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
    dest = cache / suffix.split("/")[-1]
    if not dest.exists():
        dest.write_bytes(urlopen(url + suffix, timeout=180).read())
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected file digest: {dest}")
    return str(dest)


def embed(texts):
    tokenizer = Tokenizer.from_file(
        get(
            "tokenizer.json",
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        )
    )
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    config = ort.SessionOptions()
    config.intra_op_num_threads = 3
    model = ort.InferenceSession(
        get(
            "onnx/model.onnx",
            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        ),
        sess_options=config,
        providers=["CPUExecutionProvider"],
    )
    order = np.argsort([len(x) for x in texts], kind="stable")
    vectors = np.empty((len(texts), 384))
    for k in range(0, len(order), 16):
        ix = order[k : k + 16]
        batch = tokenizer.encode_batch([texts[i] for i in ix])
        inputs = {
            name: np.array([getattr(t, prop) for t in batch], dtype=np.int64)
            for name, prop in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        hidden = model.run(None, inputs)[0]
        pooled = (hidden * inputs["attention_mask"][:, :, None]).sum(1)
        vectors[ix] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return vectors


def match(matrix):
    out = []
    for seed in range(100):
        r = np.random.default_rng(seed).permutation(len(matrix))
        pairs = []
        while len(r):
            i = r[-1]
            j = np.argmax(matrix[i, r[:-1]])
            pairs.append((i, r[j]))
            r = np.delete(r[:-1], j)
        out.append(pairs)
    return np.array(out)


def run():
    keep = masks["consistent"]
    triples = [item for i, t in enumerate(meta) if keep[i] for item in t]
    with (HERE / "data" / "links.csv").open() as f:
        ids = ["forig-" + row[c].zfill(3) for row in csv.DictReader(f) for c in "abcd"]
    with zipfile.ZipFile(cache / "li.zip") as z:
        fresh = {
            x["id"]: x
            for x in map(
                json.loads, z.open("fresh_supplement/code/data/eval_sets_fresh.jsonl")
            )
        }
        texts = [x["problem"] for x in triples] + [fresh[k]["problem"] for k in ids]
        emb = embed(texts)
        fv = emb[len(triples) :].reshape(-1, 4, 384)
        mv = emb[: len(triples)].reshape(-1, 3, 384)
        weights = []
        for block in fv:
            score = np.array(
                [sum(block[a] @ block[b] for a, b in pairs) for pairs in MATCHES]
            )
            best = np.isclose(score, score.max(), rtol=0, atol=1e-8)
            weights.append(best / best.sum())
        assert all(np.isclose(np.max(w), 1) for w in weights)
        diagnostic = [
            dict(
                block_start=ids[i * 4],
                pairing=["AB/CD", "AC/BD", "AD/BC"][np.argmax(w)],
            )
            for i, w in enumerate(weights)
        ]
        result = []
        for q in ["base", "rl"]:
            a, b = [
                read_scores(z, name + "_" + q, ids)[0] for name in ["qmath", "qwen7b"]
            ]
            g = (a[:, :, 0] - b[:, :, 0]).mean(1).reshape(-1, 4)
            for i, block in enumerate(g):
                d = [
                    sum((block[j] - block[k]) ** 2 for j, k in pairs)
                    for pairs in MATCHES
                ]
                diagnostic[i][q + "_method_minus_text_sq"] = (
                    d[0] - d[np.argmax(weights[i])]
                )
            result.append(
                dict(
                    pair=q,
                    matched=sum(w[0] for w in weights),
                    **compare(a[:, :, 0], b[:, :, 0], np.stack(weights)),
                )
            )
        write("semantic_fresh.csv", result)
        write("semantic_blocks.csv", diagnostic)
    result = []
    for j, key in [(1, "OS"), (2, "OH")]:
        v = mv[:, [0, j]].reshape(-1, 384)
        pairs = match(v @ v.T)
        for q in ["base", "rl"]:
            a, b = [
                read("s1_" + name + "_" + q)[keep][:, :, :, 0][:, [0, j]].reshape(
                    len(v), 16
                )
                for name in ["qmath", "qwen7b"]
            ]
            g = (a - b).mean(1)
            noise = (a.var(1, ddof=1) + b.var(1, ddof=1)).mean() / 16 / len(g)
            design_var = ((g[pairs[:, :, 0]] - g[pairs[:, :, 1]]) ** 2).sum(1) / len(
                g
            ) ** 2
            result.append(
                dict(
                    pair=q,
                    bank=key,
                    n=len(g) // 2,
                    mean_matches=(pairs[:, :, 0] // 2 == pairs[:, :, 1] // 2)
                    .sum(1)
                    .mean(),
                    rmse_pp=100 * np.sqrt(design_var.mean() + 5 * noise),
                )
            )
    write("semantic_perturb.csv", result)


if __name__ == "__main__":
    run()
