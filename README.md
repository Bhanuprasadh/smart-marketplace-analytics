# Smart Marketplace Search and Real-Time Analytics System (26CS5206E)

Local prototype and reproducible algorithm-engineering evaluation suite for **26CS5206E — Algorithm Engineering for Data Systems (2026–2027 Even Semester)**.

## Project Structure

```text
SMSRTAS/
├── app.py                        # Integrated Streamlit UI (Customer, Manager & Analyst views)
├── pyproject.toml                # Python package & Streamlit dependency spec
├── smsrtas/                      # Core library package organized by course modules
│   ├── models.py                 # Product, Event, JudgedQuery, CSV loaders
│   ├── module1_baseline.py       # S1–S6: Cost models, hardware access, DynamicBuffer, fingerprints, indexing
│   ├── module2_exact.py          # S7–S12: Fenwick, LazySeg, Persistent/FatNode, SA/DC3, SAM, HLD/LCT, Mo/Sqrt
│   ├── module3_probabilistic.py  # S13–S18: Bloom/Scalable/Counting/Cuckoo, HLL, CMS, t-digest, LSH/SimHash, MG/SpaceSaving
│   ├── module4_vector.py         # S19–S24: Fixed vectors, 5 metrics, RP/p-stable LSH, KD/Ball, HNSW/NSG/DiskANN, IVF/PQ/OPQ/RQ, prefilter/postfilter
│   ├── module5_streaming.py      # S25–S30: Bounded stream, WindowAnalytics, Reservoir, FM/WindowedHLL, CMS join, LRU/Belady, Drift, Pipeline
│   ├── module6_production.py     # S31–S36: Sorted postings/skip pointers/varbyte, SkipList, BM25, RRF, Reranker, VersionCache, Shards/A-B
│   └── ui/                       # Modular Streamlit views per course module
├── scripts/
│   ├── generate_data.py          # Generates products_20.csv, products_1000.csv, events.csv, judged_queries.csv, duplicate_labels.csv
│   ├── run_benchmarks.py         # Reproducible benchmarks & held-out evaluation CSVs in results/
│   └── generate_artifacts.py     # Generates L01_T01–L36_T36 session records, M1–M6 reports & acceptance CSVs
├── tests/                        # Unit, oracle, randomized, and end-to-end tests across all 6 modules
├── data/                         # Seeded local catalogue, events, judged queries, and duplicate labels
├── results/                      # Measured benchmark CSVs, held-out MRR/NDCG, and milestone evidence
└── artifacts/
    ├── sessions/                 # L01_T01.md – L36_T36.md (fixture, trace, expected vs observed, explanation)
    └── milestones/               # M1_report.md – M6_report.md
```

## Quick Start & Reproducible Verification

1. **Generate datasets:**
   ```bash
   python3 scripts/generate_data.py
   ```
2. **Run all reproducible benchmarks & held-out evaluation:**
   ```bash
   python3 scripts/run_benchmarks.py
   ```
3. **Generate all 36 session artifact records (`L01_T01`–`L36_T36`) & 6 milestone reports (`M1`–`M6`):**
   ```bash
   python3 scripts/generate_artifacts.py
   ```
4. **Run the complete unit and integration test suite:**
   ```bash
   python3 -m unittest discover -s tests -v
   ```
5. **Launch the interactive Streamlit prototype:**
   ```bash
   uv run streamlit run app.py
   ```

## Scope & Assumptions

- Exact algorithms (linear/indexed search, Fenwick, Lazy Segment Tree, Persistent Segment Tree, Suffix Array/Automaton, HLD/Link-Cut Tree, Mo's algorithm, Sharded BM25 with global corpus stats) are verified against exact reference oracles.
- Approximate methods (Bloom/Counting/Cuckoo filters, HyperLogLog, Flajolet-Martin, Count-Min Sketch, t-digest, MinHash LSH, SimHash, Misra-Gries, Space-Saving, HNSW, IVF/PQ/RQ) explicitly state assumptions and report measured errors against exact baselines.
- Local CPU prototype only: fixed vectors are deterministic local concept projections (not external paid embedding APIs), events use seeded local replay, and NUMA/GPU/DiskANN multi-tier traces are explicitly labelled as supplied traces.
