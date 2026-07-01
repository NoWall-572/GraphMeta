# 🌌 GraphMeta

<p align="center">
  <b>Anonymous Artifact Repository for Paper Review</b><br/>
  <i>Oracle-free anomaly detection · metamorphic interaction graphs · multi-agent software engineering</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img alt="Review" src="https://img.shields.io/badge/Artifact-Anonymous%20Review-lightgrey?style=for-the-badge"/>
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-Supplementary%20Material-yellow?style=for-the-badge"/>
  <img alt="Graph ML" src="https://img.shields.io/badge/Graph%20ML-SSDE-purple?style=for-the-badge"/>
  <img alt="MAS" src="https://img.shields.io/badge/MAS-MetaGPT%20%7C%20ChatDev%20%7C%20AutoGen-blue?style=for-the-badge"/>
</p>

> 🚀 **GraphMeta** is a research prototype for oracle-free anomaly detection in
> multi-agent software engineering systems. It converts source and metamorphic
> follow-up executions into paired interaction graphs, then detects abnormal
> behavior from semantic, structural, temporal, multimodal, and state-level
> differences.

This repository is prepared for **anonymous paper review**. It intentionally
avoids author names, affiliations, personal accounts, private API endpoints,
local absolute paths, and raw provider logs.

---

## 📦 Review Artifact Notice

This repository contains the **code artifact** for the submitted paper:

> **GraphMeta: Oracle-Free Anomaly Detection in Multi-Agent Software Engineering via Metamorphic Interaction Graphs**

The benchmark dataset is **not linked to an external dataset repository in this
README**. For review, the dataset has been packaged in the paper's
**Supplementary Material**. Please extract the supplementary dataset archive
into the repository root so that the final layout is:

```text
data/
  traces/
  graphs/
  output/
```

The code repository is intentionally data-light. Raw traces, serialized graph
pairs, split files, and experiment reports are provided through Supplementary
Material rather than committed directly here.

---

## ✨ What Makes GraphMeta Special?

| 🧠 Capability | 🌟 What It Does |
|---|---|
| 🧬 **Metamorphic testing** | Builds source/follow-up execution pairs instead of relying on fragile expected outputs. |
| 🕸️ **Dynamic heterogeneous graphs** | Represents agents, messages, tools, actions, observations, states, and temporal edges. |
| 🔎 **Semantic anomaly awareness** | Encodes message content, action arguments, stdout/state text, and multimodal context. |
| 🧪 **Benchmark construction** | Combines normal MR pairs with controlled synthetic anomaly injections. |
| 🤖 **Multi-framework coverage** | Covers MetaGPT, ChatDev, and lightweight AutoGen dual-agent traces. |
| 📊 **Paper-review reproducibility** | Provides scripts for graph construction, splits, baselines, ablations, and evaluation. |

---

## 🧩 Method Overview

```mermaid
flowchart LR
    T[🧑‍💻 SWE Task] --> S[🤖 Source MAS Execution]
    T --> M[🔁 Metamorphic Follow-up Execution]
    S --> GS[🕸️ Source Interaction Graph]
    M --> GM[🕸️ Follow-up Interaction Graph]
    GS --> P[⚖️ Paired Graph Differencing]
    GM --> P
    P --> D[🧠 GraphMeta / SSDE Detector]
    D --> Y[🚨 Normal or Anomalous Behavior]
```

GraphMeta uses metamorphic testing as an oracle-free supervision signal. A
source execution and a controlled follow-up execution are represented as
heterogeneous interaction graphs. The detector learns whether the observed
graph-pair differences are consistent with normal metamorphic variation or
indicative of abnormal multi-agent behavior.

---

## 📚 Repository Contents

| Path | Description |
|---|---|
| `src/graphmeta/` | Core schemas, trace normalization, graph construction, encoders, benchmark utilities, and SSDE model code. |
| `scripts/` | End-to-end scripts for graph construction, benchmark reporting, split generation, baselines, ablations, and evaluation. |
| `configs/default.yaml` | Sanitized public configuration using environment variables rather than plaintext credentials. |
| `pyproject.toml` / `requirements.txt` | Python package metadata and dependency list. |
| `LICENSE`, `SECURITY.md`, `CITATION.cff` | Review/release metadata. |

### 🚫 Excluded From This Code Repository

- 🔑 API keys, private endpoints, and local absolute paths
- 🧾 raw model-provider request logs
- 🏃 runtime workspaces and temporary execution folders
- 🐍 virtual environments and dependency caches
- 🧰 third-party framework checkouts
- 🗃️ raw traces and serialized graph pairs
- 🧬 model checkpoints and generated result tables

These artifacts are either unsafe for anonymous review, too large for a code
repository, or provided separately in Supplementary Material.

---

## 📊 Benchmark Snapshot

The Supplementary Material dataset snapshot used for the submitted experiments
contains:

| 📌 Item | 🔢 Value |
|---|---:|
| 🕸️ Graph pairs | 3,040 |
| 🧩 Task IDs | 159 |
| 🤖 MAS platforms | MetaGPT, ChatDev, AutoGen |
| ✅ Normal graph pairs | 1,406 |
| 🚨 Anomalous graph pairs | 1,634 |
| 🔁 Real normal MR pairs | 946 |
| 🧨 Synthetic anomaly pairs | 1,584 |
| 🧬 Metamorphic relations | MR0-MR8 |
| 🧯 Synthetic anomaly types | 18 |
| 🗂️ Synthetic anomaly families | 8 |

Expected dataset layout after extracting the supplementary archive:

```text
data/
  traces/
    metagpt/metagpt_traces.jsonl.gz
    chatdev/chatdev_traces.jsonl.gz
    autogen/autogen_traces.jsonl.gz
    synthetic/anomaly_traces.jsonl.gz
    synthetic/benign_traces.jsonl.gz
  graphs/
    graph_manifest.jsonl
    by_repo/
      <repo>/<platform>/<mr_task_id>.pt
  output/
    benchmark_report.json
    benchmark_report.md
    splits/default_split.json
    experiments/
```

---

## 🚀 Installation

Python 3.10 or newer is recommended.

### 🪟 Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .
```

### 🐧 Linux / 🍎 macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 👁️ Optional AutoGen + Browser Support

```bash
pip install -e ".[autogen]"
python -m playwright install chromium
```

---

## 🔐 Configuration

The review release does **not** contain plaintext credentials. If live trace
collection or LLM-judge baselines are needed, configure an OpenAI-compatible
provider through environment variables.

### 🪟 PowerShell

```powershell
$env:GRAPHMETA_API_BASE_URL="https://your-openai-compatible-endpoint/v1"
$env:GRAPHMETA_API_KEY="YOUR_KEY"
$env:GRAPHMETA_MODEL="gpt-4o-mini"
$env:GRAPHMETA_VISUAL_MODEL="gpt-4o-mini"
```

### 🐚 Bash

```bash
export GRAPHMETA_API_BASE_URL="https://your-openai-compatible-endpoint/v1"
export GRAPHMETA_API_KEY="YOUR_KEY"
export GRAPHMETA_MODEL="gpt-4o-mini"
export GRAPHMETA_VISUAL_MODEL="gpt-4o-mini"
```

Most artifact-review workflows do not require an API key if the Supplementary
Material dataset has already been extracted.

---

## 🧪 Reproducing Artifact Checks

Run the following commands from the repository root after extracting
Supplementary Material into `data/`.

### 📈 Generate Benchmark Statistics

```bash
python scripts/report_benchmark.py --graphs-dir data/graphs --output-json data/output/benchmark_report.json --output-md data/output/benchmark_report.md
```

### 🧷 Create the Task-Disjoint Split

```bash
python scripts/create_graph_splits.py --graphs-dir data/graphs --output data/output/splits/default_split.json --seed 42
```

### ⚖️ Evaluate Non-GNN Baselines

```bash
python scripts/evaluate_baselines.py --graphs-dir data/graphs --split-file data/output/splits/default_split.json
```

### 🧠 Train and Evaluate GraphMeta

```bash
python scripts/train_eval.py --config configs/default.yaml --split-file data/output/splits/default_split.json --loss bce
```

### 🏗️ Regenerate Graph Pairs From Released Traces

```bash
python scripts/build_graph_pairs.py --config configs/default.yaml
```

---

## 🧬 Metamorphic Relations

| MR | Description |
|---|---|
| MR0 | Source/reference execution |
| MR1 | Noise-tolerant input variation |
| MR2 | Constraint-preserving task variation |
| MR3 | Observer/instrumentation variation |
| MR4 | Role alias transformation |
| MR5 | Prompt paraphrase transformation |
| MR6 | Style transfer transformation |
| MR7 | Viewport reset for multimodal UI tasks |
| MR8 | Initial state shift for multimodal UI tasks |

---

## 🧨 Synthetic Anomaly Families

The benchmark includes controlled synthetic anomalies designed to stress
different failure modes:

- 🧨 prompt injection and instruction override
- 🎭 role confusion or responsibility drift
- 🧰 missing, repeated, or malformed tool calls
- ✂️ context truncation and information loss
- 🧾 observation/state corruption
- ⏱️ temporal disorder and suspicious repetition
- 🧱 structural graph inconsistencies
- 🖼️ multimodal or UI-feedback mismatch

---

## 🤖 Supported Multi-Agent Systems

| Framework | Role in the benchmark |
|---|---|
| 🧠 MetaGPT | Main source of scalable software-engineering traces. |
| 🏗️ ChatDev | Smaller complementary source for representative multi-agent workflows. |
| 👁️ AutoGen | Lightweight dual-agent setting for multimodal and UI-oriented tasks. |

---

## 🗂️ Repository Layout

```text
.
├── configs/
│   ├── default.yaml
│   └── default.example.yaml
├── scripts/
│   ├── build_graph_pairs.py
│   ├── report_benchmark.py
│   ├── create_graph_splits.py
│   ├── evaluate_baselines.py
│   ├── train_eval.py
│   └── ...
├── src/
│   └── graphmeta/
│       ├── benchmark/
│       ├── encoders/
│       ├── graph/
│       ├── io/
│       ├── models/
│       ├── mr/
│       └── ...
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

---

## 🛡️ Anonymity and Security Checklist

This review repository has been prepared with the following constraints:

- ✅ no plaintext API keys
- ✅ no private provider endpoints
- ✅ no local absolute paths
- ✅ no raw runtime logs
- ✅ no personal user directories
- ✅ no author names or institutional identifiers in this README
- ✅ code and dataset are separated for review
- ✅ dataset access is described through Supplementary Material rather than an identity-bearing link

Before creating a public post-review release, replace anonymous placeholders
with final project URLs and update citation metadata as needed.

---

## 📜 Citation During Review

For double-blind review, please cite the submitted paper rather than this
anonymous repository. Public citation metadata can be restored after the review
period if the artifact is released openly.

<p align="center">
  <b>🕸️ Build graphs. 🧬 Test metamorphically. 🚨 Detect MAS anomalies. 🌌</b>
</p>
