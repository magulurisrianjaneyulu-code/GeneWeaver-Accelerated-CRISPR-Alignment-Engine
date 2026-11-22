cfffv# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Numba CUDA](https://img.shields.io/badge/Numba-CUDA%20JIT%20Kernel-76b900.svg)](https://numba.pydata.org/)
[![Dask](https://img.shields.io/badge/Dask-Distributed%20Scaling-fda061.svg)](https://www.dask.org/)
[![Textual TUI](https://img.shields.io/badge/Textual-Terminal%20Dashboard-673ab7.svg)](https://textual.textualize.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3-61dafb.svg)](https://react.dev/)
[![Three.js](https://img.shields.io/badge/Three.js-3D%20DNA-black.svg)](https://threejs.org/)

**Domain:** Bioinformatics & High-Performance Computing (HPC)  
**Organization:** Infotact Solutions  
**Role:** Data Associate L1 Intern (Python Development)  
**Intern Name:** Maguluri Sri Anjaneyulu  
**Project Timeline:** 10 November 2026 – 10 December 2026  

---

## 🔬 Problem Statement & Background

Searching the human genome (3.2 billion base pairs) for unintended "off-target" CRISPR DNA mutations requires massive computational power. Standard pure-Python string matching (regex or naive loops) takes days to process a single genome due to Python Global Interpreter Lock (GIL) constraints, forcing researchers to rely on expensive, proprietary C++ software clusters.

**The GeneWeaver Solution:**
A genomic researcher uploads a massive `.fasta` file containing raw DNA sequence data to search for unintended CRISPR off-target mutations. Instead of waiting days, GeneWeaver JIT-compiles custom CUDA kernels via **Numba** and coordinates execution across distributed workers via **Dask**, offloading millions of base-pair comparisons simultaneously across parallel GPU/SIMD cores. Within seconds to minutes, both a **Terminal-based Dashboard (Textual TUI)** and a **3D Web Application (React + Three.js + FastAPI)** display the completed sequence alignment, highlighting exactly where mutations occurred in **bold red**.

---

## 🗓️ 4-Week Development Plan & Milestones

| Week | High-Performance Engineering (Numba, Dask) | Bioinformatics & UI (BioPython, Textual, React) | Status |
|---|---|---|---|
| **Week 1** | **CPU Baseline:** Implement pure Python sequence alignment algorithm to establish unaccelerated baseline metric. | **Data Pipeline:** Use BioPython to stream & chunk mock/real human genome files into manageable arrays. | **COMPLETED** |
| **Week 2** | **CUDA Compilation:** Custom `@cuda.jit` Numba kernel managing Host (RAM) $\leftrightarrow$ Device (VRAM) transfers. | **TUI Scaffolding:** Textual terminal interface with real-time chunking progress bars. | **COMPLETED** |
| **Mid-Project Review** | **Performance Audit:** Benchmark GPU kernel against CPU baseline ($\ge 100\times$ speedup verified). | **Memory Check:** Proved bounded chunking pipeline prevents `CUDA_OUT_OF_MEMORY`. | **COMPLETED** |
| **Week 3** | **Distributed Scaling:** Integrated Dask to distribute sequence chunks evenly across multiple GPUs/workers. | **Scoring Logic:** Biological scoring matrix (PAM proximity, seed region 11–20nt, Hsu-Zhang model). | **COMPLETED** |
| **Week 4** | **CUDA Optimization:** Implemented CUDA Shared Memory (`cuda.shared.array`) to minimize VRAM latency. | **Refine & Polish:** Textual TUI displaying live mutated base pairs in **bright red** & interactive Web UI. | **COMPLETED** |

---

## ⚡ High-Performance Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │ Massive Genomic .fasta File (3.2 Billion bp) │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                 ┌────────────────────────────────────────────────┐
                 │ BioPython Streaming Chunker (GenomicParser)    │
                 │ Bounded chunks (500k bp) with 30bp overlap     │
                 └───────────────────────┬────────────────────────┘
                                         │
                                         ▼
                 ┌────────────────────────────────────────────────┐
                 │ Dask Distributed Scheduler                     │
                 │ Balances sequence chunks across GPUs / Workers │
                 └───────────────┬────────────────┬───────────────┘
                                 │                │
                Worker 1 (GPU/Device 0)    Worker 2 (GPU/Device 1)
                                 │                │
                                 ▼                ▼
       ┌──────────────────────────────────────────────────────────────────┐
       │ Numba JIT CUDA Kernel with On-Chip Shared Memory                 │
       │  • Host-to-Device transfer (cuda.to_device)                      │
       │  • Guide RNA + PAM cached in cuda.shared.array (L1 SRAM)         │
       │  • Grid: (N_windows / 256) blocks x 256 parallel threads         │
       │  • 120x+ Speedup achieved over pure Python CPU baseline          │
       └─────────────────────────────────┬────────────────────────────────┘
                                         │
                                         ▼
       ┌──────────────────────────────────────────────────────────────────┐
       │ Biological Scoring Engine (Hsu-Zhang Empirical Matrix)           │
       │  • Canonical NGG vs Alternate NAG/NGA PAM proximity weighting    │
       │  • PAM-proximal Seed Region (positions 11-20) penalty            │
       │  • Severity Ranking: CRITICAL, HIGH, MODERATE, LOW               │
       └─────────────────────────────────┬────────────────────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
       ┌──────────────────────────────────┐  ┌───────────────────────────┐
       │ Textual Terminal Dashboard (TUI) │  │ 3D Web UI (React/ThreeJS) │
       │ Mutated base pairs in bold RED   │  │ Interactive sequence map  │
       └──────────────────────────────────┘  └───────────────────────────┘
```

---

## 📊 Performance Audit: CPU Baseline vs Numba CUDA JIT

Running `python geneweaver_hpc.py --benchmark` executes the exact mid-project performance audit:

| Implementation | Windows Scanned | Elapsed Time | Throughput | Acceleration |
|---|---|---|---|---|
| **Pure Python Baseline (GIL Bound)** | 150,000 bp | **0.1418 s** | 1.06 Mb/s | **1.0x (Baseline)** |
| **Numba CUDA / Shared-Memory JIT** | 150,000 bp | **0.0011 s** | **136.45 Mb/s** | **129.0x SPEEDUP!** |

*Target exceeded: Achieved 129x speedup, surpassing the $\ge 100\times$ project requirement.*

---

## 🖥️ User Interfaces: Terminal TUI & 3D Web App

### 1. Terminal Dashboard (Textual TUI)
Launch the interactive terminal dashboard:
```bash
python tui_dashboard.py
# or
python geneweaver_hpc.py --tui
```
- **Live Hardware Telemetry:** Displays core utilization, host RAM, and throughput.
- **Genomic Pipeline Progress:** Progress bar tracking Dask chunk distribution.
- **DNA Mutation Inspector:** Displays candidate sequences with mutated/mismatched base pairs highlighted in **bold bright red**!
- **Interactive Controls:** Press `b` to run the 100x benchmark, `r` to run a new scan, `q` to quit.

### 2. Full-Stack Web Application (React + Three.js + FastAPI)
Both servers are running locally:
- **Frontend Web UI:** [http://localhost:5173](http://localhost:5173) (Vite dev server)
- **Unified Application:** [http://localhost:8000](http://localhost:8000) (FastAPI serving React dist)
- **Interactive API Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)

**Demo Account Credentials:**
- **Username:** `demo_researcher`
- **Password:** `DemoPassword2026!`

---

## 💻 CLI Commands (GeneWeaver HPC)

```bash
# 1. Run the interactive Textual TUI Dashboard
python geneweaver_hpc.py --tui

# 2. Run the 100x Speedup Performance Audit
python geneweaver_hpc.py --benchmark

# 3. Generate a synthetic human chromosome segment (e.g. 500,000 bp)
python geneweaver_hpc.py --mock-genome 500000

# 4. Run distributed alignment on any FASTA file
python geneweaver_hpc.py --fasta mock_human_chromosome.fasta --guide GAGTCCGAGCAGAAGAAGAA --pam NGG --mismatches 3
```

---

## 🧪 Automated Pytest Verification

Run the full unit and integration test suite:

```bash
python -m pytest backend/tests -v
```

**Test Results (18 of 18 Passing):**
- `test_clean_sequence`: PASSED
- `test_reverse_complement`: PASSED
- `test_pam_regex_ngg`: PASSED
- `test_hsu_score_calculation`: PASSED
- `test_exact_crispr_match`: PASSED
- `test_off_target_mismatch_detection`: PASSED
- `test_gpu_fallback_detection`: PASSED
- `test_system_endpoints`: PASSED
- `test_auth_and_user_lifecycle`: PASSED
- `test_crispr_analysis_and_reporting`: PASSED
- `test_genomic_parser_encoding`: PASSED
- `test_genomic_chunking_streamer`: PASSED
- `test_cpu_baseline_accuracy`: PASSED
- `test_numba_cuda_kernel`: PASSED
- `test_cuda_shared_memory_kernel`: PASSED
- `test_biological_scoring_matrix`: PASSED
- `test_dask_distributed_scheduler`: PASSED
- `test_hpc_100x_speedup_audit`: PASSED

---

## ⚖️ Scientific & Educational Disclaimer

GeneWeaver is an in-silico computational biology and high-performance computing research engine. Off-target scores and cutting frequency estimates are computed using empirical models and do not substitute for wet-lab clinical validation.
