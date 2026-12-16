# How much does problem selection change a math benchmark?

Two problems can reward the same insight even when they look different. Computing a determinant and finding the volume of a parallelepiped are one example. If a benchmark can include only a subset of its questions, does knowing these relationships help it preserve the gap between two models?

**In this pilot, sampling one question per original–variant pair improved on random selection. Pairing by text alone came within 0.01 percentage points of the same estimation error.** On a separate set of distinct questions, the result depended on the models compared. Whether expert knowledge adds value beyond text remains open.

[Methods](docs/METHODS.md) · [Data audit](docs/DATA.md) · [Robustness checks](docs/CHECKS.md) · [Related research](docs/LITERATURE.md) · [Results](results/)

## What the pilot measured

For each question, take the difference between the two models’ fractions of correct answers. Estimate the average difference on the full bank using only a subset. The tables report root mean squared error (RMSE) in **percentage points** against a separate set of attempts on the full bank. Lower is better. These are comparisons on fixed collections of questions.

The primary comparison is Qwen2.5-Math-7B versus Qwen2.5-7B. The second uses their SimpleRL-Zoo versions. We use strict final-answer grades, including truncated attempts, and check an alternative grading rule. In the main calculation, each question and model receives a separate random split of its 16 recorded attempts. The analysis averages squared errors over all such splits before taking the square root.

## 1. Sampling from MATH-Perturb

Of 279 parent IDs, 278 have a reconstructed original. Two have conflicting parent metadata. The main analysis uses 276 families, each containing an original, a Simple variant and a Hard variant. Each row below uses 552 questions, combining the originals with one variant type. The two banks share their originals.

| Models | Variant | Uniform | By topic | Word overlap | MiniLM | By parent | Full bank |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Simple | 1.658 | 1.640 | 1.503 | 1.503 | 1.503 | 1.398 |
| Base | Hard | 1.574 | 1.564 | 1.526 | 1.527 | 1.524 | 1.330 |
| Tuned | Simple | 1.392 | 1.388 | 1.280 | 1.279 | 1.279 | 0.990 |
| Tuned | Hard | 1.447 | 1.443 | 1.396 | 1.396 | 1.387 | 1.051 |

All designs use 2,208 attempts per model for estimation. The first five use 276 questions with eight attempts each. The last uses all 552 with four attempts each. The reference uses eight disjoint attempts per question. If all questions are already available, wider coverage performs well. Equal numbers of attempts do not guarantee equal token costs or grading effort.

**How fragile was the lead?** On the base Simple bank, the observed gap was +2.16 percentage points. Removing any one family left it between +1.95 and +2.44. Reversing the sign required selectively removing at least 12 families under the strict grader, or eight with the alternative grader. This is a worst-case diagnostic.

[Sampling estimates](results/design.csv) · [Contextual matching](results/semantic_perturb.csv) · [Family influence](results/influence.csv) · [Attempt alignment](results/alignment.csv)

## 2. When wording and solution methods disagree

A second analysis uses 68 distinct original questions from Mao Li’s Fresh dataset. Each block was divided into [two candidate pairs](data/links.csv) by possible solution method before the model scores were examined. Each block contains four questions with the same subject and listed difficulty. These proposed links lack independent expert review.

MiniLM, a general-purpose text encoder, picked the same pairing in **14 of 17 blocks**. Only three blocks distinguish the two rules.

| Models | Random two of four | Word overlap | MiniLM | Proposed method pairs |
|---|---:|---:|---:|---:|
| Base | 4.406 | 4.378 | 4.380 | 4.277 |
| Tuned | 3.804 | 3.855 | 3.653 | 3.735 |

The method grouping had lower error for the base pair and higher error for the tuned pair. One block accounts for the entire tuned difference. A useful next test would compare independently verified mathematical links with text matching on problems where the two rules disagree, keeping topic and difficulty comparable.

[Block decisions](results/semantic_blocks.csv) · [Results by model pair](results/cross_problem.csv) · [MiniLM comparison](results/semantic_fresh.csv)

## Reproduce the analysis

With Python 3.13, check the saved tables without installing packages or downloading data.

```sh
python run.py --check-only --semantic
```

For a full recomputation, use a virtual environment. The first run downloads about 61 MB of public research data and about 92 MB for the optional MiniLM baseline. File digests are checked. Inference runs locally. No API credentials are required.

```sh
python -m pip install -r semantic-requirements.txt
python run.py --semantic
```

For the core analysis alone, install `requirements.txt` and run `python run.py`. This leaves the supplied MiniLM tables untouched. Use `--cache PATH` to reuse an existing cache. Keep Python assertions enabled.

## Sources and scope

- [Huang et al., ICML 2025](https://proceedings.mlr.press/v267/huang25k.html) created MATH-Perturb. Simple and Hard are dataset labels. Some Hard questions still admit the original shortcut.
- [Mao Li, 2026](https://arxiv.org/abs/2612.03956) provided the [archived grades, reconstructions and Fresh problems](https://github.com/maoli67660/rlvr-old-answers/releases/tag/v1.0). No new problem-solving responses were generated for this pilot. See [data provenance and reuse](docs/DATA.md).
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) supplies the frozen text baseline. Token overlap uses Jaccard similarity.
- **Scope.** The results are exploratory. This repository contains no MathDB data and is unaffiliated with MathDB or Caltech.

The current analysis supersedes the initial single-split estimate. See [what changed](docs/CHECKS.md) for the numerical reconciliation. Please keep benchmark material out of training corpora.
