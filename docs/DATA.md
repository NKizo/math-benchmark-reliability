# MATH-Perturb provenance and response audit

16 December 2026. Data checks use [Huang et al., ICML 2025](https://proceedings.mlr.press/v267/huang25k.html), [Mao Li's 2 December 2026 preprint](https://arxiv.org/abs/2612.03956), and the [v1.0 supplement](https://github.com/maoli67660/rlvr-old-answers/releases/tag/v1.0). Li's work is listed as submitted to Neurocomputing. The archive is evidence of recorded grades. Generation itself was not rerun.

## Data lineage

- The SHA-256 of the 60,151,432-byte archive equals the digest in [GitHub's release metadata](https://api.github.com/repos/maoli67660/rlvr-old-answers/releases/tags/v1.0). The archive's evaluation JSONL is byte-identical to the pilot copy. Both [official](https://github.com/Kaffaljidhmah2/MATH-Perturb/tree/df4840f680fce405c9449008564574961c7f4df1/math_perturb) files match Li on all 558 texts, answers, topics and original splits after converting numeric answers to strings.
- The [matching code](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/bench/build_eval_sets.py) infers originals with fuzzy text matches within MATH level, split and subject. ID 2179 has no reliable original in this archive. There are 278 complete triples with 16 samples per model and version. Eight Hard rows inherit a sibling's reconstruction. Separately matched Hard metadata disagrees with the canonical parent for IDs 736 and 2665. The canonical parent follows the Simple reconstruction in both. The archived parent score takes the larger of two fuzzy similarities. It reaches 90 for 268 triples, while both scores reach 90 in only 190.
- A [separate compilation](https://huggingface.co/datasets/adriansanz/math-perturb-complete/tree/44fed988e85991b652dfe04ea3ed26b29ec90420) agrees on 277 original texts and answers after stripping whitespace. ID 794 uses 4 balls in Li's file versus 5 in this compilation. Neither source proves the intended original.
- The [SimpleRL overlap table](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/data/simplerl/overlap.json) reports fuzzy similarity at least 90 to a Qwen level 3–5 training question for 256/278 originals. Of the 115 tagged test, 93 reach 90 and 92 reach 100.0 at one-decimal resolution. This is potential training exposure. A MATH split label does not guarantee a model-specific holdout.

## Mathematical checks

These are targeted examples. No prevalence estimate follows. Huang et al. [describe](https://arxiv.org/html/2502.06453v1) a method-preserving Simple variant and a method-changing Hard variant with minimal text edits. The distinction depends on what counts as a method.

- [Hard 2683](https://github.com/Kaffaljidhmah2/MATH-Perturb/blob/df4840f680fce405c9449008564574961c7f4df1/math_perturb/math_perturb_hard.jsonl#L255). For a polynomial P, the coefficient sum over terms containing y equals P(1,1) − P(1,0). This gives 60−24 = 36 on the original, 70−30 = 40 on Simple, and 5600−960 = 4640 on Hard. A single shortcut works throughout. In [ID 5](https://github.com/Kaffaljidhmah2/MATH-Perturb/blob/df4840f680fce405c9449008564574961c7f4df1/math_perturb/math_perturb_hard.jsonl#L4), the same tangency test using a zero discriminant also works across all versions.
- [Hard 18](https://github.com/Kaffaljidhmah2/MATH-Perturb/blob/df4840f680fce405c9449008564574961c7f4df1/math_perturb/math_perturb_hard.jsonl#L16). The reference gives a positive minimum with no domain restriction in the question. At x = −2.1 the floor difference equals −10 − (−27) = 17. More generally the real cube root of n³+17 works for every integer n ≤ −3, since n³+17 < (n+1)³. The solution set is unbounded below.
- [Hard 513](https://github.com/Kaffaljidhmah2/MATH-Perturb/blob/df4840f680fce405c9449008564574961c7f4df1/math_perturb/math_perturb_hard.jsonl#L52). The required common fraction does not exist. The supplied numerical expression 2 + log base 5 of 4 is irrational by unique factorization.

## Protocol and uncertainty

Li's [configurations](https://github.com/maoli67660/rlvr-old-answers/tree/v1.0/code/gcp/configs), [generation script](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/gcp/gen.py#L123-L143) and [documentation](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/README.md) specify qwen-boxed, temperature 0.6, top-p 0.95 and a cap of 3,072 generated tokens. All selected rows report a null model revision. Across 53,376 graded samples, 35,584 contain full modified responses. The 17,792 originals have grades and extracted predictions without the raw response. The pilot uses strict correct. Li's main protocol correct_srl adds the last-number fallback and changes 183 grades. [Answer extraction](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/bench/grader.py) is an imperfect final-answer proxy.

All four configurations set seed 0. The [current vLLM child-seed rule](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/parallel_sampling.py) is seed + index. Li did not pin the historical package version here. In the archived Math base model, same-index Original and Simple correctness residuals after within-question centering have pooled correlation 0.112. Simple and Hard share a 30-character answer prefix for 28.1% of aligned versus 21.1% of cyclically shifted sample indices. These diagnostics suggest dependence. The exact random-number implementation cannot be identified from these scores.

As a sensitivity analysis align versions and models by attempt number. For each original and variant form W = (A_variant − B_variant) − (A_original − B_original) at each index, using binary scores. Compute mean(W)² − sample variance(W)/16. This accounts for within-index covariance if indices are independent. Compare Hard to Simple on squared probability units.

| Triples | Count | Base difference | Tuned difference |
|---|---:|---:|---:|
| All | 278 | .02389 | .01724 |
| Exclude the seven examples above | 271 | .02558 | .01916 |
| Also require both match scores ≥90 | 185 | .03050 | .01423 |

These post hoc screens leave the direction intact. They do not address every labeling error. Raw base Math generations used 13.40 million tokens versus 9.31 million for the general base model. The same count of problems and attempts does not imply equal token cost. Disjoint run blocks test sampling within the same problem bank. A future validation should reserve entire mathematical families and new model pairs.

## Reproduction and reuse

Run python analysis/provenance.py PATH_TO_DATA_CACHE with NumPy and the four hash-checked files used in the pilot. Optional --crosscheck reads the additional compilation via the public Hugging Face rows interface. Supplying no optional flag keeps the audit offline.

Li's supplement README labels the code directory with graded samples MIT and its 260 separately authored problem pairs CC BY 4.0. The [data license](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/data/LICENSE) scopes CC BY to those new pairs. The [code license](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/LICENSE) calls for preservation of notices in copies or substantial portions of the software. [MATH-Perturb](https://github.com/Kaffaljidhmah2/MATH-Perturb/blob/df4840f680fce405c9449008564574961c7f4df1/LICENSE) uses Apache 2.0. This repository distributes analysis code, proposed links and derived summaries only. The source asks that benchmark material be excluded from training corpora.
