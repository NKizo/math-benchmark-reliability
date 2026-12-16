# Reanalysis of MATH-Perturb model gaps

This exploratory analysis uses archived correctness flags. It uses no MathDB records and makes no external model API calls. Sources are [Huang et al., ICML 2025](https://proceedings.mlr.press/v267/huang25k.html) and [Mao Li's graded archive, v1.0](https://github.com/maoli67660/rlvr-old-answers/releases/tag/v1.0). Li is responsible for matching originals, generating responses and grading them. The analyses here examine paired model differences, subset design and finite-bank ranking stability.

## Reproduction

Use Python 3.13 and NumPy 2.4.4. Supply a local cache containing [eval.jsonl](https://raw.githubusercontent.com/maoli67660/rlvr-old-answers/v1.0/code/data/eval_sets.jsonl) and [li.zip](https://github.com/maoli67660/rlvr-old-answers/releases/download/v1.0/fresh_supplement.zip). Rename downloaded files to those short names. The scripts verify their SHA-256 digests and read only data files.

```sh
python analysis/audit.py PATH_TO_CACHE
python analysis/design.py PATH_TO_CACHE
python analysis/order.py PATH_TO_CACHE
```

Tables are saved under `results/`. The main comparisons are Qwen2.5-Math-7B minus Qwen2.5-7B (base), and the corresponding SimpleRL-Zoo models (rl). These four models share a lineage. Secondary tests in audit.py compare each with its DeepSeek-Math-7B counterpart. The archive reports different quantization for DeepSeek, so these checks cannot isolate model identity. All six use temperature 0.6, template qwen-boxed and 16 recorded attempts. Correctness flags include the consequences of truncation.

## What changes under resampling?

A bank combines an original with a Simple (OS) or Hard (OH) variant. There are 278 complete IDs out of 279. The metadata for the Hard variants of IDs 736 and 2665 names different originals from those tested. The consistent subset removes these ambiguous records, leaving 276 triples. The strict check restricts all three matching scores to at least 90 and retains 190. These filters are sensitivity checks, not independent mathematical validation.

For 276 consistent families, the table reports root mean squared error (RMSE, percentage points) in estimating the difference in accuracy on all 552 questions. Uniform selection, lexical matching and family sampling use 276 questions with eight attempts each. Broad coverage uses 552 questions with four attempts each. Every strategy uses 2,208 attempts per model. The reference score uses eight disjoint attempts on all questions.

| Models | Bank | Uniform | Lexical pairs | Known family pairs | Broad coverage |
|---|---|---:|---:|---:|---:|
| Base | OS | 1.658 | 1.503 | 1.503 | 1.398 |
| Base | OH | 1.574 | 1.526 | 1.524 | 1.330 |
| Tuned | OS | 1.392 | 1.280 | 1.279 | 0.990 |
| Tuned | OH | 1.447 | 1.396 | 1.387 | 1.051 |

On these banks, known family labels reduced RMSE by 3.2–9.4% versus uniform half-bank sampling. They gave at most 0.009 percentage points of improvement over the lexical baseline. At the same number of generations, broad coverage reduced RMSE by a further 7–24% over family sampling. This is feasible if all the questions are already available and verified. Calls, tokens, problem curation and expert verification impose different costs.

## Reading the files

- **contrast.csv** measures the change in the paired gap relative to the original question. OS and OH are mean squared changes, adjusted for estimated binomial noise assuming independent runs. The contrast is OH minus OS. The offdiagonal column re-estimates it using products across distinct sample indices. Ties include ties on either item. A change in sign for one item is distinct from a change of order on an aggregate benchmark.
- **sensitivity.csv** compares the original single split of run indices 0–7 against 8–15 with exact pooling over independently randomized splits for every item and model. All RMSE columns are percentage points. The estimated_gain columns are model-based percent RMSE reductions under independent Bernoulli runs relative to a noiseless population reference. These are a separate target from the noisy held-out reference.
- **design.csv** reports exact pooled error under the specified sampling scheme. Lexical matching uses token-set Jaccard, greedy pairing under 100 random orders and uniform selection from each pair. The lexical error pools mean squared errors over these orders before taking the square root. Topic and version quotas sample half of each stratum. A missing version result reflects an odd number of items in each version stratum. The gain columns are relative percentages.
- **order.csv** reports 20,000 simulated selections per comparison from the fixed archive, with an independent split per item and model. Disagreement means opposite nonzero signs of the sampled and reference *aggregate* gaps. Same and tie outcomes are separate. The MC standard error quantifies only simulation noise. The frequencies do not quantify uncertainty about unseen tasks or the world's best model.

The lo/hi columns in sensitivity.csv and contrast.csv are exploratory 95% percentile bootstrap intervals resampling complete families 10,000 times. They assume exchangeable, independent family vectors and do not account for design choices, grading bias or multiplicity. They are sensitivity diagnostics for a curated collection.

## Exact conditional RMSE

Let M be the even number of questions. For item i let g_i be the model accuracy difference over all 16 runs and v_i the sum of the two models' sample variances of the binary flags divided by 16. Let V be the variance of the half-bank estimator computed using fixed g. Uniform sampling gives V = sample variance(g) / M. For one random member of each disjoint pair, V = sum of squared within-pair differences / M².

Randomly partition each model and item into two halves of eight. If the first-half difference is g_i + e_i, the reference is g_i − e_i. Conditional on the archive, e_i has mean zero and variance v_i. A selected item therefore has residual weight 3/M and an unselected item 1/M. Each is selected with probability one half. The exact pooled MSE is V + 5 × mean(v) / M. The mean is over all independent balanced run partitions and sampling draws. Averaging over partitions removes dependence on a single arbitrary split.

For broad coverage, use four attempts per item and a disjoint eight-attempt reference. The finite-population sampling variance of the difference of these means is the sum of the individual sample variances times (1/4 + 1/8). Averaging over all items yields 6 × mean(v) / M. Independent Monte Carlo checks verify both formulas to simulation precision.

These calculations concern a fixed finite test and the observed archive. Shared methods, topic, text similarity, train exposure, difficulty, and scoring are confounded. Generalization to new mathematical families requires new data.

## Additional checks

**Keeping run indices aligned.** In alignment.py, let m_t be the mean over the bank of binary A minus B outcomes at index t. Put c = Var_t(m_t)/16, using sample variance. Let b be the average across items of their individual sample variances of the A minus B outcome over indices, divided by 16. For a common eight-index subset of all 16 and its complement, the full-bank offset contributes 4c. Uniform half sampling contributes V + (b − c)/(M − 1). Parent sampling contributes V plus the sum of the across-index sample variances of within-pair differences divided by 16M². These follow by averaging the sample variance and the within-pair squares over all balanced splits. For full coverage with a common four-index estimator and eight different common reference indices the error variance is 6c. These scenarios preserve index association without assuming a particular historical implementation of the random seed. Version labels and indices reuse the same data. The strict subset requires both fuzzy scores at least 90. The flagged_removed subset is a post hoc screen excluding IDs 5, 18, 513, 736, 794, 2665 and 2683.

**Directed removal.** influence.py orders family contributions to the fixed 16-attempt gap by their signed support for the leader. Since families have equal size, deleting the largest k minimizes the remaining signed sum over all choices of k. Strict reversal excludes a tie. Removal changes the target bank and gives a worst-case diagnostic. This differs from the frequency with which a random design disagrees with a reference.

**Fresh originals.** The source is Mao Li's [260 new pairs](https://github.com/maoli67660/rlvr-old-answers/tree/v1.0/data) under CC BY 4.0. The 34 proposed links between 68 original IDs are provisional annotations generated from the problem statements. A language model proposed the links without access to the selected items’ scores during grouping. The links do not establish which method a solver used. Use columns a,b,c,d of links.csv to reconstruct a block. Within each block the three possible matchings are AB/CD, AC/BD, AD/BC. For two selected items the block mean has conditional sampling variance equal to the sum of the two squared differences in the matching divided by 16. Averaging over matchings reproduces uniform two-of-four sampling. With K blocks, sum block variances and divide by K². For a disjoint eight-attempt reference add the same 5 × mean(v) / M term as above with M = 4K. The 20,000-resample block bootstrap assumes exchangeability. Its percentiles are descriptive only, particularly where most blocks give identical decisions. Results from six extra base/tuned comparisons reuse the same blocks. They do not measure replication across independent datasets.

**Text comparisons.** Token overlap uses lowercase words, numbers and punctuation with set Jaccard similarity. MiniLM uses all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, 256 tokens, masked mean pooling, unit normalization and cosine similarity. This is a general English encoder. It is not a specialized mathematical retriever. The language model scores are never fed to the encoder. On Fresh, semantic_blocks.csv gives the difference between summed squared within-pair gaps under proposed and contextual pairings, before normalization. Negative favors the proposed method. On the original MATH banks, 100 shuffled orders quantify greedy matching sensitivity. These baselines cannot test every available representation.
