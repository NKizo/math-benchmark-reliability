# Robustness checks

OS combines an original with its Simple variant. OH uses the Hard variant. The base pair compares Qwen2.5-Math-7B and Qwen2.5-7B. Tuned refers to the corresponding SimpleRL-Zoo models. All reported errors are in percentage points.

**Sensitivity.** The original 6–19% relative RMSE reduction describes one specific split on 278 triples. Pooling squared errors across independently randomized 8/8 splits gives 3.16–9.20% on all 278 and 3.17–9.36% on the 276 with consistent metadata. The latter corresponds to 0.050–0.155 percentage points of RMSE. The absolute difference from either text baseline is below 0.01 points. These four related comparisons are descriptive. A secondary tuned Qwen-Math versus DeepSeek comparison on OH had a 2.10% increase in RMSE from pairing. The prompt template was shared but runtime settings differed.

**Common indices.** The archive uses a common seed. [alignment.csv](../results/alignment.csv) keeps attempt indices aligned across questions and models. Direct enumeration checks all 12,870 common 8/8 assignments for the two half-bank rules. Under this design the reduction over uniform sampling is about 2–8%. Full coverage also uses common indices for its 4-vs-8 comparison. It is nearly tied with pairing on the two base comparisons and better on the two tuned comparisons. The relative magnitudes depend on the assumed sampling procedure. See [methods](METHODS.md).

**Rank sensitivity.** In 20,000 simulated selections from the archived base OS scores the estimated lead disagreed in sign with the disjoint-run reference in 4.92% of uniform draws, 2.655% of family draws and 1.31% of all-item draws. Ties on either side were separate (0.31%, 0.34%, 0.145%). These are conditional frequencies. No single parent deletion flipped any of the four observed 16-attempt leads. For the base OS comparison the +2.16 percentage point lead ranged from +1.95 to +2.44 after omitting one family. Reversing it required selectively removing at least 12 families. That is a worst-case stress test, not a random event. Changing the grader changes this minimum to 8. See [order](../results/order.csv) and [influence](../results/influence.csv).

## A separate test on distinct questions

The analysis uses 68 distinct originals from Li's 260 Fresh pairs. The [34 candidate links](../data/links.csv) were fixed before examining the model scores for those items. Each of the 17 blocks has four different problems of the same subject and listed difficulty. No perturbed sibling is included. Subject and level labels do not perfectly match empirical difficulty. The sample was selected for convenience. The links were generated automatically, without independent expert validation. This follow-up was exploratory.

Within each block, select two uniformly or pair the questions and select one at random from each pair. The text rules maximize the sum of similarities over the three possible matchings. All designs give each problem probability one half. Absolute RMSE values refer to this smaller bank only.

| Qwen pair | Uniform within block | Token overlap | MiniLM | Proposed method | Full coverage |
|---|---:|---:|---:|---:|---:|
| Base | 4.406 | 4.378 | 4.380 | 4.277 | 3.964 |
| Tuned | 3.804 | 3.855 | 3.653 | 3.735 | 2.017 |

MiniLM recovered the proposed grouping in **14 of 17 blocks**. Only three blocks distinguish those rules. The lower error with method labels for the base pair reverses for the tuned pair. In fact one block beginning at Fresh ID 76 accounts for the entire tuned difference. On 6 additional model contrasts in [cross_problem.csv](../results/cross_problem.csv), performance relative to word overlap varies. Blocks and models are reused. The sample is too small to decide superiority.

**Example.** In a block with Fresh IDs 186, 206, 198 and 203, a determinant evaluation and a three-dimensional volume share a determinant calculation. The other two problems admit a normalized dot product. MiniLM grouped 186 with 198 instead. This is a useful diagnostic because text and method predict different groupings. The labels describe available solution paths, not the models' reasoning.
