# What would be new in a MathDB pilot?

**Evidence reviewed through 16 December 2026.** This is a targeted review of public papers, abstracts, websites and data releases. It cannot establish priority or exclude unpublished work. ArXiv links identify the versions consulted. Inclusion is independent of peer-review status.

**Question worth testing.** For known-answer problems that share a key lemma or reduction yet differ in wording, can labels assigned before seeing model answers improve estimation of the full bank’s accuracy gap between two models at a fixed number of questions? Require an advantage over topic, difficulty and text baselines on held-out families. A negative result would quantify when costly mathematical annotation adds little.

## Closest prior art

| Work | What overlaps | Implication |
|---|---|---|
| [Benchmark compression survey](https://arxiv.org/html/2610.18248v1), October 2026 | Reviews 119 papers on selection, recovery and reliability. | Define the full-bank target and track curation effort separately from generation count. |
| [Graph-based subset selection](https://arxiv.org/abs/2606.01400v2), revised 2 December 2026 | Embedding proximity graphs on four benchmarks including Omni-MATH. At mild compression, average ranking fidelity was similar to equally sized random subsets. | Graph selection is established. Global ranking correlation can miss individual near ties. |
| [Coresets Before Score Sets](https://arxiv.org/abs/2607.09739) and [Scales++](https://arxiv.org/abs/2510.26384v2) | Select using semantic embeddings or cognitive demands without historical evaluation scores. | Include a semantic baseline in addition to lexical overlap. The use of a question’s intrinsic properties is established. |
| [Evidence-Calibrated Query Clustering](https://arxiv.org/html/2605.17110v2) | Learns groups from text and model comparisons, evaluated on suites including MATH. | Separate a label-only design from methods given calibration responses. Charge those responses to the latter. |
| [MathNet](https://arxiv.org/html/2604.18584v2), §3.3 | MathNet-RAG describes 35 expert pairs sharing generalizations, common lemmas or structural reductions. The study tests giving one solution as a hint for another. | Use these relation types for annotation. The [public MathNet-Retrieve release](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve) contains generated equivalents and near misses. A separate public release of the 35 expert pair IDs was not verified. |
| [Family-DIF benchmark recomposition](https://arxiv.org/abs/2609.00482v2), NeurIPS 2026 TAE Workshop per authors | Tests near-tie order reversals against matched random subtests with disjoint model owners. “Family” means model lineage here. | Hold out model lineages as well as mathematical parents. Define a near-tie rule independently of the scores used to evaluate it. |
| [Miller](https://arxiv.org/abs/2411.00640), [multiple-model comparisons](https://arxiv.org/abs/2608.22659v2), [SOTA or Luck?, Appendix F.1](https://arxiv.org/html/2611.22227v1) | Paired differences, question clusters, multi-model inference and cluster sensitivity analyses already exist. | Treat these as methods. Separate sampling from a fixed bank from extrapolation to new mathematical families. |
| [How Benchmark Prediction from Fewer Data Misses the Mark](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c57bacb5ea621582235c54ce2a83136d-Abstract-Conference.html), NeurIPS 2025 | Many methods lose their advantage when extrapolating to stronger models. | Freeze the selection rule before testing newer models. Report an external replication separately. |
| [MATH-Perturb](https://proceedings.mlr.press/v267/huang25k.html), ICML 2025, and [Li](https://arxiv.org/abs/2612.03956), December 2026 | Study perturbation robustness and reuse of old answers. Li released [graded generations](https://github.com/maoli67660/rlvr-old-answers/releases/tag/v1.0). | The pilot reuses those grades. The original–variant relation captures shared wording, source, answer changes and potential training exposure alongside method. |

## A decisive follow-up

1. Select original tasks with independently checkable answers and an available reference solution. Two reviewers label whether a specific nontrivial lemma or reduction is present in both reference solutions. Record disagreements, alternative methods and unknown links. This label does not establish how an LLM actually solved the question.
2. Build groups of four tasks within topic and approximate difficulty. Seek two low-word-overlap method pairs and an alternative pairing by high wording similarity across methods. Lock groups without examining target-model grades. Keep all four tasks together in validation splits.
3. Compare uniformly sampling two of four against drawing one per pair under each grouping, keeping each task’s inclusion probability at one half. Add a semantic pairing from frozen embeddings. All designs estimate the same fixed-bank mean. Predefine the primary metric as RMSE in percentage points of the pairwise gap. Report replication across model lineages and sensitivity to grading and run limits.
4. Compute uncertainty over whole groups, not individual questions or model calls. If topic and method cannot be separated or the models nearly always tie, report that limitation. Report absolute errors alongside any relative reduction. Track review time. Savings in calls do not guarantee net savings.

## Scope through summer 2027

[Caltech’s announcement](https://announcements.surf.caltech.edu/index.cfm?event=ViewAODetail&id=3020&inFrame=&type=SURF&formType=AO_CIT) explicitly includes related problems with known answers, curation, benchmark design and experiments. An accessible, typed graph of verified methods remains an open dependency. A small manual sample is a viable alternative. [Epoch AI’s FrontierMath Erdős](https://epoch.ai/latest/announcing-frontiermath-erdos) evaluates formal proof attempts under a fixed budget. These public descriptions do not establish an announced head-to-head test of mathematical relations versus text for estimating pairwise accuracy gaps. Repeat the literature check before freezing the summer protocol.

## Source-specific audit

[Li, Appendix A](https://arxiv.org/html/2612.03956v1) reports fuzzy matching 278 originals out of 279 within subject and MATH split. Eight heavily altered Hard questions inherit the matching Simple item’s parent. The source also bootstraps whole originals jointly across related model comparisons. The distinguishing target of this pilot is the error of estimating the accuracy gap under alternative sampling designs.

The archive’s [grader](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/bench/grader.py) and [analysis defaults](https://github.com/maoli67660/rlvr-old-answers/blob/v1.0/code/bench/selection.py) distinguish the strict grade `correct` from Li’s main `correct_srl` grade, which can use a last-number fallback. Report the chosen grade and sensitivity to this decision. Keep source-run truncations visible in model-level summaries. The graded archive does not independently establish correctness of reasoning.
