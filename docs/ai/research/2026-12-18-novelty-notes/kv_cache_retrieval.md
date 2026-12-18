# Retrieval-based sparse attention over the KV cache, its benchmarks, and synthetic KV data

Scope note: 17 tool calls in a ~20-minute budget (searched 2026-12-18). Several entries rest on the arXiv abstract page only, and are marked "(abstract only)". Paper bodies were read in full only for VIBE (first 100k characters).

## Q1. Which systems run vector search / ANN indexes over the KV cache, and what do they report about key/query distributions and search hardness?

### Takeaway
Treating attention keys as an ANN corpus and decode queries as search queries is an established framing (2024–2026, NeurIPS, VLDB, ICML, OSDI). The main reported fact about distributions is that queries are out-of-distribution (OOD) relative to keys, so off-the-shelf indexes need to scan a large fraction of keys. None of these papers measures hubness or LID of keys, and none generates synthetic keys.

### Cited Findings
- **RetrievalAttention** (Liu et al., Microsoft Research; arXiv 2409.10516; NeurIPS 2025 main track, listed by MSR as a Best Paper Award). It builds ANN indexes over KV vectors in CPU memory and retrieves the most relevant keys at each decode step. Its central observation is the OOD gap between query and key vectors: queries lie more than 10× farther from keys than in-distribution queries do, so off-the-shelf ANN indexes have to scan about 30% of keys to retrieve accurately. Its fix is an attention-aware index built around the query distribution, and it accesses 1–3% of the data at near full-attention accuracy. It serves 128K tokens for an 8B model on one RTX 4090. — [arXiv](https://arxiv.org/html/2409.10516v3); [NeurIPS 2025 proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/4e36d4049fb0fea195a8267c8dcd0824-Abstract-Conference.html); [MSR page](https://www.microsoft.com/en-us/research/?p=1112778). (A nips.cc/virtual/2024 listing also exists, [link](https://nips.cc/virtual/2024/106433), probably a 2024 workshop version. I did not check this.)
- **RetroInfer** (Chen, Zhang, Lu et al.; arXiv 2505.02922; VLDB 2026, PVLDB 19(5):1016–1031). It is a "vector storage engine" for the KV cache built on an Attention-aWare VEctor index ("wave index") that uses tripartite attention approximation, accuracy-bound attention estimation and segmented clustering. It frames critical-token retrieval as MIPS. It reports up to 4.4× decode throughput over full attention at 120K context, and up to 12.2× over sparse baselines at 1M tokens. — [arXiv](https://arxiv.org/abs/2505.02922) (abstract only)
- **ParisKV** (Qi, Chen, Jiang, Wang, Peng, Palpanas; arXiv 2602.07721; ICML 2026). It is a GPU-native KV retrieval method: collision-based candidate selection followed by quantized inner-product reranking, with a CPU-offloaded cache for million-token contexts. Its stated motivation is that existing methods "struggle with distribution drift". It reports 17× lower decode latency than MagicPIG and 44× lower than PQCache at a million tokens. ParisKV also argues that PQCache's centroids, fixed at prefill, drift away from the true key distribution as decode keys accumulate. — [arXiv](https://arxiv.org/abs/2602.07721) (abstract only); [paper PDF](https://arxiv.org/pdf/2602.07721)
- **MagicPIG** (Chen et al.; arXiv 2410.16179; 2024, ICLR 2025 per my memory, not verified). It argues that TopK attention degrades quality on some tasks because attention is not always as sparse as assumed. It therefore samples keys with LSH instead of taking the top-k, which gives a better estimate of the attention output with guarantees. Evaluated on Llama-3.1-8B-Instruct. — [arXiv](https://arxiv.org/abs/2410.16179) (abstract only)
- **PQCache** (arXiv 2407.12820; SIGMOD 2025 per my memory, not verified). It treats KV storage and retrieval as "a typical embedding retrieval problem" and applies product quantization to each layer's and head's keys at prefill. Reports +4.60% on InfiniteBench. — [arXiv](https://arxiv.org/html/2407.12820v2)
- **SAAP, "Inference-time sparse attention with asymmetric indexing"** (arXiv 2502.08246, 2025). It also reports that keys and queries follow different distributions. It adds that RoPE scrambles bucket assignment, so it clusters keys after removing the rotary component and trains a small query classifier. — [arXiv PDF](https://arxiv.org/pdf/2502.08246); summary via [search result](https://pith.science/paper/2502.08246)
- **ClusterKV** recalls tokens by semantic cluster instead of fixed pages, with negligible accuracy loss at 32K context using a 1K–2K token budget and up to 2× speedup. **Quest** recalls at page granularity. — [PQCache v2 related work and search summary](https://arxiv.org/html/2407.12820v2); [ClusterKV arXiv 2412.03213](https://www.arxiv.org/pdf/2412.03213)
- **InfiniGen** (Lee et al., Seoul National University; OSDI 2024). It speculatively prefetches only the KV entries a later layer will need, using "key/query skewing" (per the slide deck). I did not get details of the skewing method. — [USENIX](https://www.usenix.org/conference/osdi24/presentation/lee); [arXiv 2406.19707](https://arxiv.org/abs/2406.19707v1)
- **Outlier channels in keys.** KIVI (arXiv 2402.02750; ICML 2024) finds a few fixed key channels with very large magnitudes, while value caches show no clear outlier pattern, so it quantizes keys per channel. KVQuant (arXiv 2401.18079) finds outlier channels in keys before RoPE, and reports that their magnitudes become less consistent after RoPE. — [KIVI](https://arxiv.org/html/2402.02750v2); [KVQuant](https://arxiv.org/html/2401.18079v5)
- **CTkvr** (arXiv 2512.15550) reports that queries with similar embeddings access highly similar key sets, and uses this to narrow the search. — [arXiv PDF](https://arxiv.org/pdf/2512.15550) (search snippet only)
- **Louver, "Sparse Attention as a Range Searching Problem"** (arXiv 2605.06763, 2026) uses a dynamically updated index. It measures recall as the share of exact top-k attention keys recovered during decoding, and compares against PQCache and RetrievalAttention. — [arXiv PDF](https://arxiv.org/pdf/2605.06763) (search snippet only)
- **"Attention via Black-Box Vector Search"** (Zharkov, Singal, Padaki, Andoni; arXiv 2610.10135, Oct 2026; no venue). It is a theoretical treatment of how many keys a MIPS oracle must return for an ε-accurate attention estimate: Θ(√n/ε) keys with one index, and O(log n + 1/ε²) keys with Θ(log n) indices. It treats the index as a black box and names no HNSW or IVF experiments. — [arXiv](https://arxiv.org/abs/2610.10135) (abstract only)

### Inferences
- In this literature "search hardness" means the scan fraction or top-k recall each system needs to reach full-attention accuracy. It is reported as a property that motivates a new index design, not measured as a dataset statistic (LID, hubness, relative contrast) or used as a target to reproduce.
- The facts these papers report (query/key OOD gap, outlier key channels, RoPE disturbing clustering, drift of key statistics during decode) are things a synthetic generator would have to reproduce. As far as I found, none of them asks whether a generator reproduces them.
- All the models named are dense 7–8B models (Llama-3/3.1-8B, Yi-6B). I found no paper that captures keys from a large MoE model such as Llama 4 Scout, or that restricts capture to global (non-chunked) attention layers. I did not search specifically for this, so treat it as unconfirmed.

### Gaps
- I did not open the full RetroInfer, PQCache or ClusterKV papers, so I have nothing on their per-head analyses of key distributions or the attention-sink handling in their indexes.
- I did not get details of the InfiniGen skewing method or its relation to outlier channels.
- Attention sinks (StreamingLLM) and massive activations were not covered with a fetched source.

## Q2. How are these systems benchmarked, and does any work release KV traces or key/query sets as an ANN benchmark?

### Takeaway
The systems are evaluated end-to-end on long-context task suites (RULER, LongBench, InfiniteBench, needle-in-a-haystack), with throughput and latency on top. However, at least one general ANN benchmark, **VIBE** (2025–2026), already ships attention key/query datasets as OOD MIPS workloads. So "attention keys as an ANN benchmark" already exists, but in a small form: one head from each of two dense models.

### Cited Findings
- **VIBE: Vector Index Benchmark for Embeddings** (Jääsaari, Hyvönen, Ceccarello, Roos, Aumüller; arXiv 2505.17810, v1 May 2025, v3 Aug 2026; I found no venue). It includes MIPS datasets for approximate attention, built from **one selected attention head** of Yi-6B-200K and of Llama-3-8B-Instruct-262k:
  - Yi: 187,843 keys, 186,843 training queries, 1,000 test queries, 128 dimensions, inner product.
  - Llama: 256,921 keys, 255,921 training queries, 1,000 test queries, 128 dimensions.
  - It does not name the layer or head, the text fed to the model, or the context length.
  - Corpus–query shift is the largest of all VIBE datasets, and larger for Llama than for Yi.
  - At 95% recall, general-purpose methods struggle: Glass and hnswlib do not reach 50% average recall at any configuration, and ScaNN and IVF-PQ do worse than IVF. OOD-specific methods (RoarGraph, MLANN with random forests, LoRANN) do best.
  - It does not report relative contrast for these sets, because relative contrast is not meaningful for negative inner product. It does not report LID or hubness for them.
  - It notes that recall may not be the right metric for attention, because attention quality depends on output error rather than exact top-k recovery.
  - It does not claim to be the first attention-derived ANN benchmark.
  — [arXiv HTML](https://arxiv.org/html/2505.17810)
- **Zarc** (Dongfang Zhao; arXiv 2611.29252, Nov 2026; preprint with a Zenodo record). It is an exact k-NN system that reports retrieving the exact top-10 attention keys on **eleven open LLMs**, 2.2×–13.1× faster than exhaustive search. It also reports that bf16 FlashInfer misses the exact top-64 for most queries in million-token sparse attention. From the abstract alone, I cannot tell whether the key sets are released. — [arXiv](https://arxiv.org/abs/2611.29252) (abstract only)
- Task-level benchmarks used by KV methods include RULER, LongBench and GSM8K (GVote, ICLR 2026), NIAH (DapQ), and InfiniteBench (PQCache). — [GVote arXiv 2509.03136](https://arxiv.org/html/2509.03136v1); [DapQ arXiv 2603.11564](https://arxiv.org/html/2603.11564); [PQCache](https://arxiv.org/html/2407.12820v2)
- Expected Attention (arXiv 2510.00636) releases a library that benchmarks over 20 KV-compression methods. This is a benchmark of compression methods, not a key/query vector dataset. — [arXiv PDF](https://arxiv.org/pdf/2510.00636)
- Generic OOD-ANN work (RoarGraph, arXiv 2408.08933; TIGER, arXiv 2612.08964) studies OOD queries on graph indexes using cross-modal data, not attention data. — [RoarGraph](https://arxiv.org/pdf/2408.08933); [TIGER](https://arxiv.org/pdf/2612.08964)

### Inferences
- VIBE is the closest prior work on the benchmarking side. Our capture is larger and more structured: many heads, global layers of a large MoE model, and long books as context, with per-layer and per-head corpora. Our gate also uses fixed-effort HNSW recall, HNSW reach and IVF scan ratio instead of recall–QPS curves. These are differences in scale and protocol, not a new idea in themselves.
- VIBE's finding that hnswlib stays below 50% recall on attention MIPS is consistent with ours that real key sets are hard to search. A paper should cite it and compare protocols.

### Gaps
- I did not check whether VIBE's attention datasets are downloadable, or whether Big-ANN or ann-benchmarks have added LLM attention data. I ran no targeted search on Big-ANN 2025/2026.
- I did not establish whether Zarc releases its eleven-model key sets.

## Q3. Has anyone built a generative model or synthetic generator of KV caches, attention keys/queries or hidden states for benchmarking or simulation, rather than for compression?

### Takeaway
I found no work that generates synthetic attention keys or queries as a replacement benchmark dataset, and none that matches a generator to real search difficulty. Two kinds of nearby work exist. Generative models of LLM residual activations target steering and interpretability. "Synthetic queries" in KV-compression papers come from the real model and are used to choose which keys to evict.

### Cited Findings
- **Generative Latent Prior / "Learning a Generative Meta-Model of LLM Activations"** (Luo, Feng, Darrell, Radford, Steinhardt; arXiv 2602.06964, Feb 2026; no venue). It trains diffusion models on about one billion residual-stream activations to learn the distribution of internal states. The diffusion loss scales smoothly with compute. The prior is used to keep steered activations on the natural distribution, which improves fluency. Its uses are steering and probing, not benchmarking. — [arXiv](https://arxiv.org/abs/2602.06964) (abstract only); [HF page](https://huggingface.co/papers/2602.06964)
- **GVote** (ICLR 2026) samples synthetic queries and keeps the union of keys they need. Synthetic-query attention correlates with ground-truth attention at Pearson r = 0.7759. This is for compression. — [arXiv](https://arxiv.org/html/2509.03136v1)
- **DapQ** (arXiv 2603.11564) appends a synthetic pseudo-context so that the model produces pseudo-queries for decode positions, then evicts keys with them. It reports up to 99.5% on NIAH at a 3% KV budget. This is for compression. — [arXiv](https://arxiv.org/html/2603.11564)
- **Expected Attention** (arXiv 2510.00636) estimates attention from a modelled distribution of future queries instead of sampling them. This is a distributional model of queries for compression. — [arXiv PDF](https://arxiv.org/pdf/2510.00636)
- A small GitHub simulation (crzyc0d3r/latent-sparse-attention-sim) generates Gaussian keys with planted needle keys to benchmark latent sparse attention. It does not model real query/key geometry. — [GitHub](https://github.com/crzyc0d3r/latent-sparse-attention-sim)

### Inferences
- Expected Attention and GVote show that others model the query distribution to predict attention. Our generators instead target the joint key/query geometry that determines index difficulty. That target appears to be unexplored.
- GLP is the closest generative-modelling precedent: a learned generator of LLM internal states, judged by downstream usefulness. A paper could position our generators as "GLP-style generators judged by index difficulty instead of steering fluency". Our finding that synthetic sets come out too easy, because they miss within-token joint structure beyond the covariance, is a negative result that GLP-style work does not test.

### Gaps
- I did not search for simulation and trace-replay tools in LLM serving (for example vLLM or Vidur simulators, or KV-trace datasets for cache-policy studies). These may model KV *access patterns*, but would not generate vector contents.
- I did not search the general literature on synthetic ANN data generators. That is presumably covered by another researcher.

## Q4. Is there work on hubness, LID or intrinsic dimension of attention keys/queries or hidden states?

### Takeaway
Hubness and intrinsic dimension have been studied for LLM prediction vectors, token embeddings and hidden states. I found no paper that measures hubness or LID of **attention key sets as an ANN corpus**. VIBE explicitly leaves these statistics out for its attention sets.

### Cited Findings
- **"Prediction Hubs are Context-Informed Frequent Tokens in LLMs"** (arXiv 2502.10201, 2025). It gives a theoretical and empirical analysis of hubness in autoregressive transformers. It finds that hubness in next-token prediction (context vector against unembedding) is benign and tracks token frequency, while other similarity comparisons on hidden representations show "nuisance hubness" that should be reduced. — [arXiv](https://arxiv.org/html/2502.10201v1)
- **"A Hub of Short Rows Inflates Intrinsic Dimension Estimation of Token Embeddings"** (Alexandre Quemy; arXiv 2608.29702, Aug 2026; submitted to the NeurReps Workshop at NeurIPS 2026). A cluster of short rows near the origin of a token-embedding table biases TwoNN-style ID estimators upward. Removing the hub, or normalizing rows, gives narrow ID ranges across eleven models (estimates of 10–17 for Pythia at every size, against a previously reported 27→122). Its scope is embedding tables, not keys. — [arXiv](https://arxiv.org/abs/2608.29702)
- **"Query Expansion and Key Specialization in Transformer Attention Geometry"** (Gupta et al.; arXiv 2609.34273; ACML 2026). In small GPT-style models, query participation ratio expands during training while key dimensionality shrinks, and shrinking keys sharpen attention. In pretrained families the trend is not universal. — [arXiv](https://arxiv.org/abs/2609.34273)
- A KV-eviction paper (KeyDiff, arXiv 2504.15364) cites prior work arguing that hidden states, keys and queries are approximately collinear. — [arXiv PDF](https://arxiv.org/pdf/2504.15364) (search snippet only)
- VIBE leaves relative contrast out for its attention MIPS sets and reports no LID or hubness for them. — [arXiv HTML](https://arxiv.org/html/2505.17810)

### Inferences
- A per-layer, per-head characterization of attention key sets by LID, hubness, relative contrast and IVF imbalance, tied to measured HNSW and IVF difficulty, appears to be new. Our observation that real key sets have strong hubs is not reported in the KV-retrieval papers I found.
- Quemy's result (short-norm rows forming a hub that inflates TwoNN ID) is a methodological warning for any LID numbers we report on key sets. It also resembles our own earlier observation that hubs are short-norm rows in other datasets.

### Gaps
- I did not search for spectral or anisotropy studies of key caches specifically, for example "keys concentrated in a narrow cone" or attention-sink key geometry.

---

## Verdict on novelty

**Not novel:**
- Treating LLM attention keys and queries as an (OOD, MIPS) ANN search workload. RetrievalAttention, RetroInfer, PQCache, ParisKV and others do this for inference.
- Packaging attention keys and queries as an ANN benchmark. VIBE does this, at small scale.
- Reporting that queries are out-of-distribution relative to keys, and that off-the-shelf HNSW and IVF struggle on such data.

**Apparently novel** (no prior work found within this search budget):
1. Building **generators of synthetic KV data** (keys/queries or the hidden state `h` that produces them) as stand-in ANN benchmarks.
2. **Gating those generators on measured index difficulty**: HNSW recall@10 at fixed ef, HNSW reach, IVF scan ratio and recall at fixed nprobe.
3. The **diagnostic findings**:
   - synthetic sets come out too easy to search;
   - real difficulty comes from within-token joint structure beyond the covariance;
   - real key sets have strong hubs.
4. Capture from a **large MoE model's global-attention layers over long books**, per head. I did not confirm this with a targeted search.

**Closest three works:**
1. **VIBE** (Jääsaari et al., arXiv 2505.17810, 2025–2026). It is an ANN benchmark containing attention key/query MIPS datasets from Yi-6B and Llama-3-8B, and it finds that HNSW stays below 50% recall. It uses real data only, one head per model, and no hubness or LID analysis. — https://arxiv.org/html/2505.17810
2. **RetrievalAttention** (Liu et al., NeurIPS 2025). It characterizes the query–key OOD gap and the roughly 30% scan needed by off-the-shelf indexes over KV caches. — https://arxiv.org/html/2409.10516v3
3. **Generative Latent Prior** (Luo et al., arXiv 2602.06964, 2026). It trains diffusion generators of LLM residual activations, but judges them by steering and probing, not by search difficulty. — https://arxiv.org/abs/2602.06964

Runner-up: ParisKV (ICML 2026) on key-distribution drift during decode.
