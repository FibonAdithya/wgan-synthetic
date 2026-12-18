# Training losses that make a generator reproduce nearest-neighbour structure (hubness, LID, relative contrast, query-key margins)

Scope note: searched 2026-12-18 with generic technical queries only (about 20 searches, no full-text fetches because of the 20-minute deadline). Most findings come from search-result abstracts and excerpts, not from reading the papers in full. Entries marked "(background, not re-checked this session)" are standard references that I cite from prior knowledge; their URLs are the canonical arXiv/proceedings ones, but I did not open them in this session.

## Loss A: matching the joint distribution of per-point soft-kNN descriptors (soft k-occurrence, local LID, local relative contrast) with MMD or sliced Wasserstein

### Takeaway
Each ingredient of Loss A exists separately: LID used inside GAN or SSL training, hubness-aware losses for retrieval embeddings, differentiable kNN relaxations, and MMD over distributions of local structural statistics. The last of these is only used to evaluate graph generators. I found no work that builds a per-point descriptor vector from soft kNN quantities and matches its joint real-vs-generated distribution as a training loss. The closest analogues are GraphRNN-style MMD over local graph statistics (evaluation only), CrossLID (LID across real and generated sets, used for oversampling, not as a differentiable loss), LDReg (a differentiable loss on local distance distributions, but with the target of raising LID, not matching a reference), and Gromov-Wasserstein GANs (they match pairwise-distance structure, not local descriptor distributions).

### Cited Findings

**LID inside generative or representation training**
- CrossLID (Barua et al., arXiv 2019, 1905.00643): an evaluation measure that estimates the LID of real points with respect to neighbourhoods drawn from generated samples. It is reported to correlate with GAN training progress and to be sensitive to mode collapse. The authors also use it during training to find poorly covered classes, and they bias the discriminator through oversampling of those classes. This is a sampling heuristic, not a gradient through LID. — [arXiv 1905.00643](https://arxiv.org/abs/1905.00643)
- A later GAN-evaluation survey says it is unclear whether CrossLID applies to complex, high-dimensional data where local dimensionality is hard to define. — [Borji, Pros and Cons of GAN Evaluation Measures: New Developments, arXiv 2103.09396](https://arxiv.org/pdf/2103.09396)
- LID-based submanifold-alignment regularisers for GAN inpainting (arXiv 1908.00211): the authors use LID to measure how well the local submanifold around a restored image matches the one around the original, and build image-level and patch-level regularisers from it. Closeness to Loss A: it matches LID between paired real and generated samples, not a distribution of descriptors across a set. — [arXiv 1908.00211](https://arxiv.org/pdf/1908.00211.pdf)
- LDReg (Huang, Campello, Erfani, Ma, Houle, Bailey; ICLR 2024): argues that self-supervised representations can be high-dimensional globally while collapsing locally. It derives a Fisher-Rao metric between local distance distributions at a small radius and uses it as a regulariser that raises local dimensionality. It is the most principled differentiable LID loss I found. However, its target is "more LID", not "match a reference LID distribution". — [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/496d8e7c79c39e284d3b461d3fed13d7-Abstract-Conference.html); [arXiv 2401.10474](https://arxiv.org/abs/2401.10474v2)
- Generated data has intrinsic dimension bounded by the latent noise dimension, and too small a latent dimension prevents covering the real manifold. — [arXiv 1807.03923](https://arxiv.org/pdf/1807.03923); a 2024 preprint tracks intrinsic dimension and topological features of GAN manifolds over training epochs — [arXiv 2403.05033](https://arxiv.org/pdf/2403.05033); Pope et al., "The Intrinsic Dimension of Images" (ICLR 2021) — [arXiv 2104.08894](https://ar5iv.labs.arxiv.org/html/2104.08894)

**Hubness in training objectives**
- Hubness-aware loss for visual-semantic embeddings (HAL; arXiv 1911.10097, AAAI): identifies hubs from mini-batch and whole-training-set statistics and weights them more heavily in a triplet loss in proportion to their hub size, reducing hubness. Purpose: reduce hubness, not reproduce a target hubness. — [arXiv 1911.10097](https://arxiv.org/pdf/1911.10097v1.pdf)
- noHub / noHub-S (arXiv 2303.09352, CVPR 2023): shows that hubness can be eliminated when embeddings are uniform on the hypersphere, and optimises a KL-based loss that trades uniformity against preserving local similarity. — [arXiv 2303.09352](https://arxiv.org/abs/2303.09352)
- Hub-VAE (arXiv 2211.10469): uses a hubness score (how often a point appears in others' kNN lists) to regularise a VAE, together with a contrastive margin term on nearest neighbours. It is the only generative model I found with hubness inside the objective. It uses hubs as a prior or anchor, not as a distribution to match. — [arXiv 2211.10469](https://arxiv.org/pdf/2211.10469)
- NeighborRetr (CVPR 2025): reduces hub centrality during training for cross-modal retrieval and builds on HAL-style hub scaling with a kNN margin. — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_NeighborRetr_Balancing_Hub_Centrality_in_Cross-Modal_Retrieval_CVPR_2025_paper.pdf); dual-bank Sinkhorn normalisation for hubness reduction — [arXiv 2508.02538](https://arxiv.org/html/2508.02538v1)
- Differentiable contextual (neighbour-of-neighbour) similarity loss for metric learning (arXiv 2210.01908): notes that contextual similarity is non-differentiable because it uses indicator functions over neighbour sets, and derives a differentiable surrogate. This is a template for a "soft k-occurrence". — [arXiv 2210.01908](https://arxiv.org/pdf/2210.01908v1)
- Hubness priors for GAN latent sampling (Liang, Wu, Lai, Qin; ICML 2022): hub latents (high k-occurrence in latent space) give higher-quality images; used for sampling, not training. — [PMLR v162](https://proceedings.mlr.press/v162/liang22b.html)
- Post-hoc hubness reduction for Sentence-BERT (NLDL 2024), defining k-occurrence as the number of times x occurs in the kNN lists of all points. — [arXiv 2311.18364](https://arxiv.org/abs/2311.18364)
- I found no paper with a soft (temperature-relaxed) k-occurrence used as a training target to match a reference hubness distribution. A search for exactly that returned only the hubness-reduction works above. — search result summary, query "soft k-occurrence differentiable hubness regularizer"

**Differentiable kNN and differentiable sorting**
- Neural Nearest Neighbors Networks (Plötz & Roth, NeurIPS 2018): a continuous deterministic relaxation of kNN selection, differentiable in the pairwise distances, that recovers hard kNN as temperature goes to 0. This is the standard building block for soft k-occurrence and soft kNN distances. — [NeurIPS 2018](https://papers.nips.cc/paper/7386-neural-nearest-neighbors-networks); [arXiv 1810.12575](https://arxiv.org/pdf/1810.12575)
- Differentiable sorting: Cuturi et al. (NeurIPS 2019) frame sorting as entropy-regularised OT; Blondel et al. (ICML 2020) give O(n log n) soft sort/rank that returns values or ranks rather than permutation matrices; Petersen et al. (ICML 2021) relax sorting networks; Petersen et al. (ICML 2022) build a differentiable top-k loss on these; LapSum (arXiv 2503.06242) builds soft top-k from Laplace sums with better time and memory scaling. — [Differentiable sorting networks, arXiv 2105.04019](https://arxiv.org/pdf/2105.04019); [Monotonic differentiable sorting networks, arXiv 2203.09630](https://arxiv.org/pdf/2203.09630); [Differentiable top-k classification learning, arXiv 2206.07290](https://arxiv.org/pdf/2206.07290); [LapSum, arXiv 2503.06242](https://arxiv.org/pdf/2503.06242v2); Cuturi, Teboul, Vert 2019 — [arXiv 1905.11885](https://arxiv.org/abs/1905.11885) (background, not re-checked this session); Blondel et al. 2020 — [arXiv 2002.08871](https://arxiv.org/abs/2002.08871) (background, not re-checked this session)
- No head-to-head benchmark of all differentiable sorters under one protocol was found. — search result summary for the sorting query above

**Matching distributions of local structure, topology, or geometry**
- GraphRNN (You et al., ICML 2018) evaluates generated graphs by MMD between the real and generated distributions of degree, clustering coefficient and orbit counts. Structurally this is the same statistic as Loss A (MMD over distributions of per-node local descriptors), but it is used only for evaluation and on graphs, not as a loss on a kNN graph of vectors. — [arXiv 1802.08773](https://arxiv.org/pdf/1802.08773)
- Critique: MMD-based graph metrics give one number per statistic and can be inadequate; the choice of kernel and its parameters changes rankings (O'Bray et al., ICLR 2022). — [arXiv 2201.09871](https://arxiv.org/pdf/2201.09871)
- Gromov-Wasserstein GAN (Bunne, Alvarez-Melis, Krause, Jegelka; ICML 2019): trains a generator by comparing intra-space pairwise distance matrices across spaces with a normalised entropic GW discrepancy. It matches relational structure, so it is the closest "match the geometry, not the points" GAN loss. It works on full pairwise distances, so it does not single out kNN-tail behaviour such as hubs or contrast. — [PMLR v97](https://proceedings.mlr.press/v97/bunne19a.html)
- Topological Autoencoders (Moor, Horn, Rieck, Borgwardt; ICML 2020): a differentiable loss that aligns persistent-homology signatures of input and latent mini-batches, with a stability result at mini-batch level. — [PMLR v119](https://proceedings.mlr.press/v119/moor20a.html)
- Persistent-homology regularisers for generative models are expensive on large point clouds; arXiv 2501.14641 studies scalable topological regularisers and compares MMD with and without a persistence term. — [arXiv 2501.14641](https://arxiv.org/pdf/2501.14641)
- Topology distance between real and generated feature sets via Vietoris-Rips persistence — [arXiv 2002.12054](https://arxiv.org/pdf/2002.12054v1.pdf)
- Precision-Recall Divergence (Verine et al., NeurIPS 2023): trains GANs and flows to optimise a chosen precision/recall trade-off by showing each trade-off corresponds to an f-divergence. Closest "manifold metric as a loss" work. Note the classical kNN-ball precision/recall estimators are not used as the loss directly. — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/67159f1c0cab15dd34c76a5dd830a389-Abstract.html)

**The ANN-difficulty statistics themselves**
- Relative contrast (He, Kumar, Chang; ICML 2012): ratio of mean distance to nearest-neighbour distance; values near 1 mean NN search is barely meaningful; linked analytically to LSH complexity. — [arXiv 1206.6411](https://arxiv.org/abs/1206.6411)
- Aumüller & Ceccarello (SISAP 2019; Information Systems 2021): LID, local relative contrast and query expansion each let one pick real-data query sets spanning a wide range of difficulty; they report that real benchmark datasets are not diverse (results on one predict others), and that graph indexes tend to find all or none of a query's neighbours. — [arXiv 1907.07387](https://arxiv.org/pdf/1907.07387); [Information Systems 2021](https://www.research.unipd.it/retrieve/901e85da-9f3c-4cd9-9202-a8561418867c/1-s2.0-S0306437921000569-main.pdf)

### Inferences
- Loss A combines three known parts: the N3-style soft kNN relaxation, the standard LID MLE / relative-contrast / k-occurrence statistics, and GraphRNN-style MMD over per-node descriptor distributions. The new parts are (a) using the descriptor-distribution MMD as a generator training loss for vector data rather than as an evaluation, and (b) matching the joint distribution of the descriptors. Part (b) addresses the trade-off seen in our runs, where fixing one statistic moved another, because a joint match penalises an LID gain bought by contracting the set.
- Loss A is a matched-reference objective. HAL, noHub, LDReg and NeighborRetr all push a statistic in one direction (less hubness, more LID). The objective "reproduce the real data's hubness, including its hubs" does not appear in the literature I found, and it is the opposite of what retrieval-embedding work wants.
- GW-GAN shows that a relational loss can train a generator, and it is the strongest baseline to compare against. A reviewer would ask why the descriptor MMD is better than GW on kNN-truncated distance matrices.

### Gaps
- I did not fetch full texts, so I cannot confirm that CrossLID's training use has no differentiable component, or what HAL's exact local/global hub estimate is.
- I found no work on sliced Wasserstein over local-descriptor distributions specifically; I did not search the point-cloud generation literature (local geometric feature losses there may be close).
- I did not check whether any 2025-2026 synthetic-tabular or synthetic-embedding paper uses kNN-statistic matching as a loss; a targeted search on "privacy-preserving synthetic embeddings kNN" was not run.

## Loss B: losses on query-key score-gap distributions at the top-k boundary and on how true neighbours spread across fixed IVF cells (soft assignment)

### Takeaway
Work on learned retrieval trains encoders and indexes jointly, and work on LLM KV-cache retrieval trains hash, score or gating functions against true top-k attention. Both aim to make search easier or more accurate. I found no work that uses the score margin at the top-k boundary, or the spread of neighbours across IVF cells, as a distribution to match so that a generator reproduces real search difficulty. The tools exist: differentiable top-k, entropic or Sinkhorn soft k-means, and asymmetric query/key partitions. The objective is new as far as these searches show.

### Cited Findings

**Query-key retrieval in LLM attention (why queries and keys must be modelled separately)**
- RetrievalAttention (arXiv 2409.10516; ENLSP workshop 2024, later NeurIPS 2025 per Microsoft Research page): queries and keys in attention come from different distributions, so off-the-shelf ANN indexes do poorly. Its Mahalanobis analysis reports queries over 10x farther from keys than in-distribution pairs. It builds a query-aware index, training-free, and reaches near full-attention accuracy reading 1-3% of keys. — [arXiv 2409.10516](https://arxiv.org/abs/2409.10516); [Microsoft Research](https://www.microsoft.com/en-us/research/publication/retrievalattention-accelerating-long-context-llm-inference-via-vector-retrieval/?lang=ko-kr). The NeurIPS 2025 best-paper claim comes from a search summary and was not verified.
- Asymmetric partitioning for KV retrieval (FAIR at Meta, arXiv 2502.08246): partitions keys and queries separately because vector search here is out-of-distribution, with k-means trained offline on held-out keys. — [arXiv 2502.08246](https://arxiv.org/html/2502.08246v1)
- Spotlight Attention (arXiv 2508.19740): learns non-linear hash functions for queries and keys with a Bradley-Terry ranking objective, evaluated by overlap with true top-k attention. Closest "ranking loss at the top-k boundary on queries/keys", but it trains a retriever, not a generator. — [arXiv 2508.19740](https://web3.arxiv.org/pdf/2508.19740)
- KVpop (arXiv 2607.05061): learns per-entry retention scores with a loss evaluated at the eviction boundary under a top-k budget. — [arXiv 2607.05061](https://arxiv.org/pdf/2607.05061)
- TRIM-KV (arXiv 2512.03324): trains gates with distillation plus a memory-capacity loss. — [arXiv 2512.03324](https://arxiv.org/pdf/2512.03324v2)
- ParisKV (arXiv 2602.07721): drift-robust KV retrieval for long contexts. Title from search results only; contents not checked. — [arXiv 2602.07721](https://arxiv.org/pdf/2602.07721)
- No paper in the results trains keys and queries with a margin objective for ANN retrieval. — search result summary for the KV query above

**Index-aware embedding training**
- EHI (Kumar, Mittal, Gupta, Kusupati, Dhillon, Jain; arXiv 2310.08891): end-to-end learning of a dual encoder and an IVF-like tree index, described as the first method to learn the encoder and the indexer jointly. — [arXiv 2310.08891](https://arxiv.org/abs/2310.08891v1)
- Distill-VQ (arXiv 2204.00185, SIGIR 2022): jointly learns IVF and PQ by distilling rankings from dense embeddings. — [arXiv 2204.00185](https://arxiv.org/pdf/2204.00185)
- Poeem (SIGIR 2021): PQ index trained jointly with the retrieval model. — [arXiv 2105.03933](https://arxiv.org/pdf/2105.03933v2)
- RepCONC (IJCAI 2022): joint dual-encoder + PQ training with constrained clustering, because quantisation is non-differentiable. — [arXiv 2110.05789](https://arxiv.org/pdf/2110.05789.pdf)
- Differentiable soft k-means with cluster-size constraints via entropic OT (Genevay, Dulac-Arnold, Vert; arXiv 1910.09036). This is the natural tool for a soft-IVF-assignment term. — [arXiv 1910.09036](https://pdf.arxiv.org/pdf/1910.09036)
- BalLOT, balanced k-means with OT/Sinkhorn (arXiv 2512.05926) — [arXiv 2512.05926](https://arxiv.org/pdf/2512.05926); e-means, a balanced variant evaluated for billion-scale IVF (arXiv 2611.09501) — [arXiv 2611.09501](https://arxiv.org/pdf/2611.09501)

**Query hardness and workload generation (the target statistics)**
- Hephaestus (KDD 2025): generates query workloads at a target hardness using relative contrast. Slides report an IVF index inspecting about 4.6% of the data at RC about 4 and about 45% at RC about 1.09. — [KDD 2025 slides](https://helios2.mi.parisdescartes.fr/~themisp/publications/kdd25-hephaestus-slides.pdf); related paper — [research.unipd.it](https://research.unipd.it/retrieve/1c5d255e-0704-47cf-9aa9-77a1e5249dee/3711896.3737383.pdf)
- HCBGen (filtered ANN, VLDB 2026 per project page): hardness-controlled benchmark generator for filtered ANN queries. — [arXiv 2606.14193](https://arxiv.org/pdf/2606.14193); [project page](https://aidas-lab.github.io/FANN_Benchmark/)
- NVIDIA cuVS synthetic dataset generation: fits a per-cluster statistical fingerprint from a real sample and generates larger data. The docs say random vectors are no substitute because clustering, neighbour density and intrinsic dimensionality drive ANN behaviour. — [cuVS docs](https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/cu-vs-bench-tool/synthetic-dataset-generation)
- These generators place queries or fit parametric clusters; none trains a generator with a gradient loss on margins or IVF spread (from the abstracts and docs; full texts not read).

### Inferences
- Loss B's two terms correspond to quantities that ANN difficulty research already uses: the top-k score gap generalises relative contrast and epsilon-hardness to inner-product query-key search, and neighbour spread across IVF cells is what Hephaestus's "fraction inspected" measures. The new step is making them differentiable distribution-matching targets for a generator, with queries and keys modelled separately (RetrievalAttention shows they are out-of-distribution with respect to each other).
- Spotlight Attention and KVpop show that losses evaluated at the top-k boundary train stably for keys and queries. This supports the feasibility of the margin term, but those methods train a retriever towards high recall, which is the opposite direction.
- For the IVF term, fixing the k-means centroids (fitted on real keys) and using a softmax or entropic-OT soft assignment of each true neighbour avoids the non-differentiability problem that RepCONC and Distill-VQ work around. Fixed centroids also leave a route for the generator to game the term (see pitfalls).

### Gaps
- I did not search the learning-to-hash literature for margin losses (e.g. triplet or ranking hashing). Those train an encoder, not a generator, so I expect them to be distant, but this is unverified.
- I did not find work that reports the distribution of top-k score gaps for real LLM attention as a quantity. Papers report recall and attention-mass coverage instead.
- Venue claims for 2025-2026 KV papers (KVpop, TRIM-KV, ParisKV, Spotlight) were not checked; I treat them as arXiv preprints.

## Known pitfalls

### Takeaway
The literature supports four of the failure modes we have seen or expect. kNN estimators of LID are biased and have high variance at small neighbourhoods and small samples. MMD metrics over local statistics depend on the kernel. Losses that push a single statistic, such as LDReg or hubness reduction, change that statistic and leave others free, which matches the contraction we saw. Persistent-homology and kNN losses scale poorly with batch size. I found no paper that studies Goodhart effects of optimising ANN-hardness statistics directly.

### Cited Findings
- LID MLE is only asymptotically unbiased; small neighbourhoods give high variance and bias, and larger k pulls in non-local points; k, sampling rate and ensemble size jointly set bias/variance (bagging for LID, arXiv 2603.24384, 2026). — [arXiv 2603.24384](https://arxiv.org/pdf/2603.24384)
- Nearest-neighbour ID estimators underestimate in high intrinsic dimension; corrected estimators exist (Machine Learning journal, Springer). — [Springer s10994-012-5294-7](https://link.springer.com/content/pdf/10.1007/s10994-012-5294-7.pdf)
- Using all pairwise distances within the neighbourhood (ALID) gives between k and k(k+1)/2 measurements and helps at small sample sizes. — [NII TR 16-007E](https://www.nii.ac.jp/TechReports/public_html/16-007E.pdf)
- A 2026 study reports that larger k gives more accurate LID in theory but smaller k worked better downstream. — [arXiv 2610.40736](https://arxiv.org/pdf/2610.40736)
- MMD over graph statistics depends on kernel and its parameters and can rank generators inconsistently. — [O'Bray et al., arXiv 2201.09871](https://arxiv.org/pdf/2201.09871)
- Conventional metrics, including intrinsic-dimension estimates, can fail to capture generated-sample quality. — [search summary pointing to a 2025 Neurocomputing paper, SISSA repository](https://iris.sissa.it/retrieve/37872dc8-393c-4f00-ad79-598fc868a52a/1-s2.0-S0925231225026487-main_compressed.pdf) (not read)
- Persistent-homology losses are costly on large point clouds, which limits batch size. — [arXiv 2501.14641](https://arxiv.org/pdf/2501.14641); TopoAE's stability result holds at mini-batch level, so the loss sees only mini-batch topology — [PMLR v119](https://proceedings.mlr.press/v119/moor20a.html)
- HAL needs global (whole-training-set) statistics in addition to mini-batch ones to identify hubs, which indicates that mini-batch hubness alone is not reliable. — [arXiv 1911.10097](https://arxiv.org/pdf/1911.10097v1.pdf)
- Uniform spreading on the sphere removes hubness entirely (noHub). A hubness-reducing gradient can therefore always succeed by spreading the set, and a matching loss has to forbid this. — [arXiv 2303.09352](https://arxiv.org/abs/2303.09352)
- Graph indexes tend to find all or none of a query's neighbours, so mean recall hides per-query behaviour. A loss that matches mean margins may therefore still miss the per-query bimodality. — [arXiv 1907.07387](https://arxiv.org/pdf/1907.07387)

### Inferences
- Batch-size dependence: k-occurrence, LID and relative contrast all depend on how many points are in the reference set (hubness grows with n and with intrinsic dimension). Descriptors computed inside a training batch therefore differ from the full-corpus values our gates use. The real descriptors for the MMD should be computed at the same batch size and k as the generated ones, rather than taken from full-corpus targets. Otherwise the generator is asked to match numbers it cannot reach at that batch size.
- Gradient sparsity: hard kNN gives gradients only to the k selected neighbours, and soft relaxations at low temperature approach this. Temperature annealing (N3, differentiable sorters) is the standard fix, but at high temperature the soft statistics are no longer the quantities being gated, which is another route for a Goodhart gap.
- Goodhart: with fixed IVF centroids, a generator can match the cell-spread term by placing points on cell boundaries in ways real data does not. With a joint descriptor MMD, it can match descriptors while drifting off-support. Training should always be paired with held-out statistics that the loss does not see: recall/QPS curves on HNSW/IVF, and centroids refitted on the generated data.
- Our observed LID-regulariser contraction fits the general pattern: LDReg and the hubness reducers move one statistic, and nothing in those objectives constrains global scale or spread. A joint-descriptor loss, or a GW/pairwise-distance term added alongside it, is the literature-consistent fix. That it fixes our case is a hypothesis, not a result.

### Gaps
- I found no paper that measures Goodhart effects of optimising ANN-hardness statistics.
- I found no quantitative study of how k-occurrence skewness varies with sample size; the dependence is well known in the hubness literature (Radovanović et al., JMLR 2010, background, not re-checked this session: [JMLR](https://www.jmlr.org/papers/v11/radovanovic10a.html)), but I did not verify specific numbers.

## Novelty verdict

### Takeaway
Loss A: moderately novel. It combines known parts in a new way for a new purpose, and the closest works are GraphRNN-style descriptor MMD (evaluation only), CrossLID, LDReg, Hub-VAE and GW-GAN. Loss B: more novel. I found no generator trained to match query-key top-k margin distributions or IVF neighbour spread. The closest works are retriever-side (Spotlight Attention, KVpop, EHI, Distill-VQ) and workload-side (Hephaestus, HCBGen, Aumüller & Ceccarello). Both verdicts are based on abstracts and search summaries from a 20-minute search, not a systematic review.

### Cited Findings
- Loss A closest works, in order of closeness:
  1. GraphRNN MMD over per-node degree/clustering/orbit distributions: the same statistic, used for evaluation on graphs. — [arXiv 1802.08773](https://arxiv.org/pdf/1802.08773)
  2. CrossLID: LID across real and generated sets, used in training only through oversampling. — [arXiv 1905.00643](https://arxiv.org/abs/1905.00643)
  3. LDReg: a differentiable loss on local distance distributions with a one-directional target. — [arXiv 2401.10474](https://arxiv.org/abs/2401.10474v2)
  4. Gromov-Wasserstein GAN: matches relational geometry, not kNN descriptors. — [PMLR v97](https://proceedings.mlr.press/v97/bunne19a.html)
  5. Hub-VAE / HAL: hubness inside the objective, as something to reduce or exploit. — [arXiv 2211.10469](https://arxiv.org/pdf/2211.10469); [arXiv 1911.10097](https://arxiv.org/pdf/1911.10097v1.pdf)
  6. TopoAE / topology regularisers: match topology signatures, not kNN statistics. — [PMLR v119](https://proceedings.mlr.press/v119/moor20a.html)
- Loss B closest works:
  1. Spotlight Attention: a ranking loss on query/key hashes against true top-k. — [arXiv 2508.19740](https://web3.arxiv.org/pdf/2508.19740)
  2. KVpop: a loss evaluated at the top-k eviction boundary. — [arXiv 2607.05061](https://arxiv.org/pdf/2607.05061)
  3. EHI / Distill-VQ: differentiable IVF assignment trained jointly with embeddings. — [arXiv 2310.08891](https://arxiv.org/abs/2310.08891v1); [arXiv 2204.00185](https://arxiv.org/pdf/2204.00185)
  4. Hephaestus / HCBGen: generate workloads at a target hardness using relative contrast or alpha-hardness, without a gradient loss. — [KDD 2025 slides](https://helios2.mi.parisdescartes.fr/~themisp/publications/kdd25-hephaestus-slides.pdf); [arXiv 2606.14193](https://arxiv.org/pdf/2606.14193)
  5. RetrievalAttention / asymmetric partitioning: establish that query-key search is out-of-distribution, which motivates modelling queries and keys separately. — [arXiv 2409.10516](https://arxiv.org/abs/2409.10516); [arXiv 2502.08246](https://arxiv.org/html/2502.08246v1)

### Inferences
- Loss A: a reviewer will see it as "GraphRNN-style MMD as a training loss, over soft-kNN descriptors". The publishable parts are (i) the matched-reference objective, which reproduces hubs instead of removing them, (ii) the joint matching that prevents the single-statistic trade-offs, and (iii) evidence that it beats single-statistic regularisers and GW-GAN on downstream index recall/QPS curves. The concept alone is not enough without that evidence.
- Loss B: the generator-side use of top-k margin and IVF-spread distributions seems new. Its natural setting, synthetic KV caches with separate query and key distributions for benchmarking attention retrieval, also has no generative prior work in what I found. It is the stronger novelty claim of the two, provided it is shown to transfer to indexes not used in the loss (HNSW, or IVF with refitted centroids).
- Risk to both claims: point-cloud generation and synthetic-tabular-data work may contain local-statistic matching losses that these searches did not reach.

### Gaps
- Not covered within the deadline: point-cloud generation losses (local geometric feature matching), learning-to-hash margin losses, kNN-graph matching losses (e.g. graph-matching or neighbourhood-embedding losses in t-SNE/UMAP-style parametric training), and SISAP 2025-2026 proceedings beyond the Aumüller & Ceccarello line.
- No full-text reads, so the novelty verdicts rest on abstracts and search summaries.
