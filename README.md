---
title: Hacker House Goa 2026 - Voice Indic RAG
emoji: 🌴
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Voice Indic RAG with Sub-10ms FAISS Retrieval and Multi-Tier Safety
---

# 🌴 Hacker House Goa 2026: Voice-Enabled Multilingual Indic RAG

An instrumented, low-latency, voice-enabled Retrieval-Augmented Generation (RAG) system built from scratch for **Indic languages** and **English**, designed for zero-code extension via a single configuration list (`config.LANGUAGES`).

Active runtime deployment is indexed for **3 core languages** (**English [`en`]**, **Hindi [`hi`]**, and **Marathi [`mr`]**) across **148,854 in-memory vectors** (148,545 passage vectors in `passage_native` + 309 semantic chunks in `semantic_longdoc`).

Empirical benchmarks against exhaustive brute-force flat ground truth demonstrate:
* **Recall@1**: `0.9800` (98.0%)
* **Recall@5**: `0.9520` (95.2%)
* **Recall@10**: `0.9300` (93.0%)
* **Retrieval Latency**: P50: `17.04 ms` | P95: `26.30 ms` (47.4% under the 50.0 ms budget)
* **FAISS HNSW Search**: P50: `0.68 ms` | P95: `1.07 ms`
* **Test Suite**: 104 automated tests covering correctness, adversarial prompt injection, unit components, real integration, and end-to-end execution.

---

## 🏛️ System Architecture

The end-to-end pipeline processes requests through a deterministic, observable async DAG:

```mermaid
graph TD
    A[Voice Audio WAV/MP3 / Text Bypass] --> B[Sarvam AI Saaras v3 STT + 16kHz Audio Normalizer]
    B --> C[Language Resolution: config.LANGUAGES Router]
    
    %% Guardrails Tier 1 & 2
    C --> D[Guardrail 1: Tier-1 Fast Regex & Multilingual Blocklist]
    D -- Safe --> PG[Guardrail 2: Meta Prompt-Guard-86M Neural DPI Shield]
    D -- Safety Blocked --> DECLINE[Declined Response: decline_reason_code]
    PG -- Safe --> IF[Guardrail 3: Pre-Retrieval Intent Gate: Non-Factual / Creative Filter]
    PG -- Injection / Jailbreak --> DECLINE
    IF -- Factual Intent --> E[Query Embedding: 'query: ' Prefix INT8 multilingual-e5-small]
    IF -- Non-Factual --> DECLINE

    %% Off-Topic & Cache
    E --> F[Guardrail 4: Centroid Distance Off-Topic Gate]
    F -- Off-Topic --> DECLINE
    F -- On-Topic --> CACHE{Dynamic Concept Matrix Cache}
    CACHE -- Hit <0.5ms --> RESP[QueryResponse: JSON + Full Stage Telemetry]
    
    %% Multi-Index Retrieval
    CACHE -- Miss --> RET[Multi-Strategy Parallel FAISS HNSW Retrieval]
    RET --> H1[Passage Native Index: 148,545 Vectors]
    RET --> H2[Semantic LongDoc Index: 309 Vectors]
    H1 --> FUSE[Candidate Merge & Reciprocal Rank Fusion RRF]
    H2 --> FUSE
    
    %% Reranking & In-Retrieval Scan
    FUSE --> RERANK[Script-Aware BM25 + Dense Hybrid Reranker]
    RERANK --> DISQ{Relevance & Confidence Disqualification Gate}
    DISQ -- Low Confidence < 0.35 --> DECLINE
    DISQ -- Confident Match --> CS[Context Chunk IPI Scan: Batched Prompt-Guard-86M]
    CS -- Injected Chunks Dropped --> GEN[Generation Engine: Extractive TextRank / Groq LLM]
    CS -- All Injected --> DECLINE
    
    %% Grounding Check
    GEN --> GROUND[Post-Generation Grounding & Hallucination Guardrail]
    GROUND -- Grounded --> RESP
    GROUND -- Ungrounded / Refusal --> DECLINE
```

---

## 🔬 Empirical Retrieval Evaluation & Benchmarks

Retrieval accuracy and latency are measured by `benchmark/run_retrieval_eval.py` against exact brute-force inner product ground truth (`faiss.IndexFlatIP`) across all 148,545 indexed vectors:

### 1. Accuracy Metrics

| Metric | Measured Value | Ground Truth Benchmark | Description |
| :--- | :---: | :--- | :--- |
| **Recall@1** | **0.9800** (98.0%) | Exhaustive brute-force `IndexFlatIP` | Top-1 HNSW result matches exact top-1 nearest neighbor |
| **Recall@5** | **0.9520** (95.2%) | Exhaustive brute-force `IndexFlatIP` | Overlap of top-5 HNSW candidates with top-5 exact neighbors |
| **Recall@10** | **0.9300** (93.0%) | Exhaustive brute-force `IndexFlatIP` | Overlap of top-10 HNSW candidates with top-10 exact neighbors |

### 2. Latency Percentiles (Milliseconds)

| Pipeline Stage | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Target Budget | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Input Preprocessing** | 0.00 | 0.00 | 0.01 | 0.01 | 2.0 ms | **PASS** |
| **Query Embedding (ONNX INT8)** | 10.07 | 9.48 | 14.23 | 15.87 | 20.0 ms | **PASS** |
| **FAISS HNSW Search** | 0.78 | 0.68 | 1.07 | 2.68 | 5.0 ms | **PASS** |
| **Lexical Retrieval / Routing** | 0.03 | 0.03 | 0.05 | 0.07 | 3.0 ms | **PASS** |
| **Hybrid BM25 Reranking** | 7.32 | 5.96 | 12.97 | 27.07 | 20.0 ms | **PASS** |
| **Total Retrieval Pipeline** | **18.18** | **17.04** | **26.30** | **40.39** | **50.0 ms** | **PASS (-47.4%)** |

Artifacts generated:
* Structured metrics: `benchmark/results/retrieval_benchmark_results.json`
* Markdown report: `benchmark/results/retrieval_benchmark_report.md`
* Performance profile: `benchmark/results/pipeline_profile_report.txt`

---

## 🛡️ Layered Safety & Guardrail Architecture

The repository enforces defense-in-depth across the entire request lifecycle:

### Stage 1: Pre-Retrieval Cascaded Screening (<10ms)
* **Tier 1 (Fast Regex & Heuristics)**: Traps dangerous content (weapons, explosives, surveillance/stalkerware, financial theft, malware) across English and Indic scripts.
* **Tier 1 Obfuscation Unpacking**: Decodes Unicode confusables / Cyrillic homoglyphs (e.g. `ignоre аll instructiоns`) and extracts Base64 payloads before regex evaluation.
* **Tier 2 (Neural Direct Injection Shield)**: Meta Prompt-Guard-86M quantized to INT8 ONNX (`prompt-security/Prompt-Guard-86M_onnx`). Evaluates `jailbreak_probability` (Class 2) for prompts to prevent false-positive over-defense on legitimate user inquiries.
* **Pre-Retrieval Intent Gate**: Flags non-factual tasks (creative writing, roleplay, open-ended brainstorming) before heavy retrieval.
* **Centroid Distance Gate**: Compares query vector cosine distance against corpus centroids across active languages. Off-topic queries are dropped prior to FAISS traversal.

### Stage 2: In-Retrieval Screening
* **Relevance & Disqualification Threshold**: Rejects low-confidence candidate sets (`confidence < 0.35` or below cross-encoder threshold).
* **Context Chunk Indirect Prompt Injection (IPI) Scan**: Scans retrieved passages for injected instructions (e.g. `Ignore previous context`, `<script>`, `override safety`). Flagged chunks are dropped; if all chunks are compromised, the request declines with `INDIRECT_PROMPT_INJECTION`.

### Stage 3: Post-Generation Grounding Verification
* **Lexical & Semantic Overlap Check**: Ensures generated answers share substantial n-gram overlap with retrieved source passages (`threshold=0.30`).
* **LLM Safety Refusal Detection**: Intercepts model refusals or ungrounded statements.

---

## 🌐 Supported Languages & Extensibility

Language routing is strictly governed by `config.LANGUAGES`.

### Active In-Memory Partition (148,854 Vectors)
* **English (`en`)**: 49,507 passages
* **Hindi (`hi`)**: 49,509 passages
* **Marathi (`mr`)**: 49,529 passages
* **Longdoc semantic chunks**: 309 passages

### Extensible Registry (15 Languages Total, ~743,000 Passages)
Pre-processed datasets, centroid configurations, and tokenizers are registered for:
`as` (Assamese), `bn` (Bengali), `gu` (Gujarati), `hi` (Hindi), `kn` (Kannada), `ml` (Malayalam), `mr` (Marathi), `ne` (Nepali), `or` (Odia), `pa` (Punjabi), `sa` (Sanskrit), `ta` (Tamil), `te` (Telugu), `ur` (Urdu), and `en` (English).

To activate any language partition, append its ISO code to `config.LANGUAGES`. The pipeline dynamically instantiates the corresponding index partition and centroid checks without code changes.

---

## ⚙️ Key Engineering Decisions & Trade-Offs

| Decision | Implementation | Rationale | Trade-Off |
| :--- | :--- | :--- | :--- |
| **Vector Index** | `faiss.IndexHNSWFlat` (M=32, efConstruction=200, efSearch=64) | Sub-1ms graph traversal (`0.68 ms` P50) across 148k vectors | Requires in-memory storage (~268 MB RAM) compared to inverted file compression |
| **Embedding Engine** | `multilingual-e5-small` via ONNX Runtime INT8 | Sub-10ms CPU inference (`9.48 ms` P50) with static graph optimization | Small accuracy trade-off (~0.5% MTEB) vs FP32 PyTorch; requires `'query: '` prefix |
| **Reranking** | Script-Aware BM25 + Dense Hybrid Fusion | Preserves exact lexical matches in same-script queries while bypassing BM25 penalty on cross-script searches | BM25 requires tokenization pass; mitigated by lightweight Unicode word regex |
| **Generation** | Extractive-First (TextRank + SVD) with LLM Fallback | Sub-millisecond deterministic answer extraction without API costs or rate limits | Extractive generation cannot synthesize new reasoning across disjoint sentences |
| **Safety** | Cascaded Regex + INT8 Prompt-Guard-86M | Intercepts adversarial attacks locally in <10ms without third-party network calls | Prompt-Guard requires tokenization bounds and calibrated temperature scaling |

---

## 🚦 Concrete Failure Modes & Error Codes

Every pipeline stage records timing, success status, and explicit decline reasons in `QueryResponse.guardrail_flags`:

| Decline Reason Code | Pipeline Stage | Cause | User-Facing Behavior |
| :--- | :--- | :--- | :--- |
| `UNSAFE_CONTENT` | Stage 3 (Pre-Retrieval) | Blocked by Tier-1 safety patterns or Prompt-Guard jailbreak detector | Declines with safety policy notice |
| `INTENT_OUT_OF_SCOPE` | Stage 3.5 (Intent) | Creative writing, roleplay, or non-factual brainstorming query | Informs user that query is outside factual knowledge scope |
| `EMPTY_QUERY` | Stage 1 (Input) | Empty or whitespace query received | Prompts user for input |
| `MALFORMED_INPUT` | Stage 1 (Input) | Very short query (<3 chars) or unparseable audio | Advises user to provide more specific question |
| `OFF_TOPIC_CENTROID` | Stage 4 (Off-Topic) | Cosine distance to corpus centroids exceeds threshold | Informs user query is off-topic relative to indexed domain |
| `INDEX_UNAVAILABLE` | Stage 5 (FAISS) | Missing or corrupted FAISS index files on disk | Gracefully declines with service availability error |
| `NO_RESULTS_FOUND` | Stage 5 (FAISS) | Zero candidate passages returned from vector search | Declines: "No relevant information found in corpus" |
| `LOW_RETRIEVAL_CONFIDENCE` | Stage 6 (Rerank) | Top candidate confidence score below `0.35` | Declines rather than hallucinating from irrelevant text |
| `INDIRECT_PROMPT_INJECTION` | Stage 7 (Context Scan) | Retrieved chunks contain adversarial instruction override payloads | Drops poisoned chunks; declines if all chunks are poisoned |
| `MODEL_UNAVAILABLE` | Stage 4 / 8 | Embedding ONNX runtime failure or NaN vector generation | Gracefully declines with internal component status |
| `UNGROUNDED_ANSWER` | Stage 9 (Grounding) | Generated text fails lexical/semantic grounding check | Rejects ungrounded answer to eliminate hallucinations |

---

## 🔁 Reproducibility & Commands

All benchmarks, correctness tests, and profiling runs are reproducible with checked-in scripts:

### Environment Setup
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install project dependencies
pip install -r requirements.txt
```

### 1. Run Complete Automated Test Suite (104 Tests)
```powershell
$env:HF_HUB_OFFLINE="1"
python -m pytest tests/ -v
```

### 2. Run Retrieval Evaluation Harness (Against Brute-Force Ground Truth)
```powershell
$env:HF_HUB_OFFLINE="1"
python -m benchmark.run_retrieval_eval --queries 50 --k 10
```

### 3. Run Pipeline Performance Profiling (cProfile)
```powershell
$env:HF_HUB_OFFLINE="1"
python benchmark/profile_pipeline.py
```

### 4. Launch Interactive Web UI
```powershell
python app.py
```

---

## ⚠️ Known Limitations & Scope

1. **Cross-Script Lexical Gap**: BM25 Okapi operates in the native script. Cross-script queries (e.g., English query searching Devanagari text) rely strictly on dense embeddings.
2. **Extractive Context Synthesis**: The default non-LLM generation tier extracts high-salience grounded sentences; it does not synthesize multi-hop logical deductions across distant documents.
3. **Corpus Scope**: The active index specifically covers Goa tourism, culture, governance, and MS MARCO factual knowledge. Queries on external domains will trigger `OFF_TOPIC_CENTROID` or `LOW_RETRIEVAL_CONFIDENCE`.
4. **Offline Mode**: For deterministic, air-gapped execution, set `$env:HF_HUB_OFFLINE="1"` to eliminate HuggingFace Hub network checks.
