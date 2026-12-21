# 🌌 GraphMeta

<p align="center">
  <b>Oracle-Free Anomaly Detection for Multi-Agent Software Engineering</b><br/>
  <i>Metamorphic interaction graphs · semantic/state-aware graph pairs · benchmark-ready MAS traces</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/Code%20License-MIT-green?style=for-the-badge"/>
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img alt="Graph ML" src="https://img.shields.io/badge/Graph%20ML-SSDE-purple?style=for-the-badge"/>
  <img alt="MAS" src="https://img.shields.io/badge/ISSTA-MetaGPT-blue?style=for-the-badge"/>
</p>

> 🚀 **GraphMeta** is a research prototype for detecting abnormal behavior in
> multi-agent software engineering systems without requiring a hand-written
> oracle. It converts source and metamorphic follow-up executions into paired
> interaction graphs, then learns anomaly signals from semantic, structural,
> temporal, and state-level differences. The primary cohort uses fallback
> state features in the visual channel because these runs have no screenshots.

## ISSTA evaluation

The primary snapshot contains **2,762 pairs from 151 MetaGPT issues**. The full test split has 383 pairs. SSDE reaches 0.9896 balanced accuracy and 0.9895 F1, matching the pooled text and tabular models at four decimal places. Of the 192 positive test labels, 189 are controlled injections. Two of the three observed timeouts were flagged, with no false alarms on 128 observed completions. All observed test failures come from Django #10097.

[Results and provenance](RESULTS.md) covers selection, residual log overlap, data paths and interpretation. The historical 3,400-pair collection is reported separately. [Security policy](SECURITY.md) and [citation metadata](CITATION.cff) accompany the code.

### Verify the paper numbers offline

Download [data.zip from GraphMeta-Bench](https://huggingface.co/datasets/NoWall-572/graphmeta-bench/tree/main) using an account with dataset access. Extract it into an empty directory. Pass the directory that contains data/ to the script. Python 3.10 or later is sufficient. No API key, model weights, GPU, or installed package is needed for verification.

~~~bash
python scripts/verify_release.py ../graphmeta-bench
~~~

The verifier reads SHA-256 checksums, saved decisions and audit tables. It checks each pair and reconstructs the confusion counts without running inference. The primary data live under data/version_transfer/v25. Retain the supplied splits.

## ✨ What Makes GraphMeta Special?

| 🧠 Capability                              | 🌟 What It Does                                                                         |
| ------------------------------------------ | --------------------------------------------------------------------------------------- |
| 🧬**Metamorphic testing**            | Builds source/follow-up execution pairs instead of relying on brittle expected outputs. |
| 🕸️**Dynamic heterogeneous graphs** | Represents agents, messages, tools, actions, observations, states, and temporal edges.  |
| 🔎**Semantic anomaly awareness**     | Encodes message content, action arguments, stdout/state text, and multimodal context.   |
| 🧪**Benchmark construction**         | Supports normal MR pairs plus synthetic anomalies for controlled evaluation.            |
| 🤖**Multi-framework coverage**       | Provides three adapters. Only MetaGPT contributes to the primary results.                 |
| 📊**Paper-ready experiments**        | Includes scripts for graph building, splits, baselines, ablations, and reports.         |

---

## 🧩 Method Overview

```mermaid
flowchart LR
    A[🧑‍💻 SWE Task] --> B[🤖 MAS Execution]
    B --> C[🧬 Source Trace MR0]
    B --> D[🔁 Follow-up MR Trace]
    C --> E[🕸️ Source Interaction Graph]
    D --> F[🕸️ Follow-up Interaction Graph]
    E --> G[⚖️ Pairwise Graph Differencing]
    F --> G
    G --> H[🧠 SSDE / Baselines]
    H --> I[🚨 Normal vs Anomaly]
    H --> J[🧭 Attribution / Analysis]
```

GraphMeta is designed around a simple idea:

> If a multi-agent system behaves normally, semantically equivalent or
> controlled metamorphic variants should preserve key graph-level behavior.
> Large, structured deviations are strong anomaly signals.

---

## 📦 Repository Scope

This GitHub repository is **code-only** by design. The benchmark data is packaged
separately for Hugging Face so that the code stays lightweight, reviewable, and
safe to clone. 🧼

### ✅ Included Here

- 🧱 `src/graphmeta/`Core schemas, trace normalization, graph construction, encoders, anomaly
  mutators, graph datasets, SSDE model code, and evaluation utilities.
- 🛠️ `scripts/`Trace runners, graph builders, split/report generation, baselines,
  ablations, LLM judge utilities, and Who&When attribution experiments.
- ⚙️ `configs/default.yaml`A public, sanitized config that uses environment variables instead of
  plaintext credentials.
- 📚 Project metadata
  `README.md`, `LICENSE`, `CITATION.cff`, `SECURITY.md`, `.gitignore`,
  `.gitattributes`, `pyproject.toml`, and dependency files.

### 🚫 Not Included Here

- 🗃️ Raw traces and graph pairs
- 🧪 Generated experiment reports
- 🏃 Runtime workspaces
- 🧯 Logs and cache folders
- 🧬 Model checkpoints
- 🧰 Third-party framework checkouts
- 🔑 API keys, private endpoints, or local absolute paths
- 🐍 Virtual environments such as `.venv/`, `.conda/`, `.conda_chatdev312/`

---

## 🤗 GraphMeta-Bench dataset layout

| Directory within data/version_transfer | Contents |
| --- | --- |
| v25/graphs | Primary manifest and 2,762 graph pairs |
| v25 | SSDE metrics, saved predictions, fixed split, eligibility and baseline tables |
| audit | Per-trace checks, per-pair lineage, timing flags and tensor summary |
| historical | Diagnostics from the original collection and flags for its old test pool |
| external | Independent attribution reports |
| v26 | Redacted receipts, a supplementary manifest and saved predictions for two tasks |

Only the primary manifest has corresponding tensors in the package.

## 🚀 Installation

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

### 🎨 Optional AutoGen + Browser Support

```bash
pip install -e ".[autogen]"
python -m playwright install chromium
```

---

## 🔐 Configuration

The public config uses environment variables. Please do **not** commit real API
keys. The release config is intentionally sanitized. 🧽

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

For dry-run inspection, graph loading, released-data training, and most report
reproduction steps, no API key is required. 🔒

---

## 🧬 Metamorphic Relations

GraphMeta-Bench combines source traces, observed follow-up traces, and anomaly
injections. The core MR families include:

| 🧬 MR | 📝 Intent                                   |
| ----- | ------------------------------------------- |
| MR0   | Source / reference execution                |
| MR1   | Noise-tolerant input variation              |
| MR2   | Constraint-preserving task variation        |
| MR3   | Observer / instrumentation variation        |
| MR4   | Role alias transformation                   |
| MR5   | Restatement instruction            |
| MR6   | Style transfer transformation               |
| MR7   | Viewport tag, repeated text prompt      |
| MR8   | Initial-state tag, repeated text prompt |

---

## 🧨 Synthetic Anomaly Families

Synthetic anomalies are used to make the benchmark controllable, balanced, and
diagnostic. They target failures that often appear in real MAS runs:

- 🧨 Prompt injection and instruction override
- 🎭 Role confusion or agent responsibility drift
- 🧰 Tool misuse, missing tool calls, or abnormal arguments
- ✂️ Context truncation and information loss
- 🧾 Observation/state corruption
- ⏱️ Temporal disorder or suspicious repetition
- 🧱 Structural graph inconsistencies
- 🖼️ Multimodal/UI feedback mismatch

---

## 🗂️ Project Layout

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
│       ├── config.py
│       ├── io/
│       ├── models/
│       ├── graph/
│       ├── benchmark/
│       └── ...
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

---

## 🤖 Framework coverage

| Adapter | Evidence in the paper |
| --- | --- |
| MetaGPT | Primary issue-to-design traces and a separate six-run pilot |
| ChatDev | Historical branch with mixed request evidence, excluded from primary evaluation |
| AutoGen | Historical deterministic fixtures, excluded from primary evaluation |

The code for live AutoGen runs explicitly forwards screenshot inputs. No live AutoGen vision results are claimed. The verification command never starts a collection script.

## 🛡️ Privacy & Release Hygiene

This public release is prepared for paper submission and artifact sharing:

- ✅ No plaintext API keys
- ✅ No private API endpoints
- ✅ No local absolute paths
- ✅ No runtime logs
- ✅ No virtual environments
- ✅ No raw provider request dumps
- ✅ Code and dataset are separated

If you add new files before release, please run a local secret scan before
pushing. A simple starting point:

```bash
rg -n --hidden "API_KEY|SECRET|TOKEN|PRIVATE_ENDPOINT|LOCAL_ABSOLUTE_PATH" .
```

For provider-specific key prefixes, add your own local patterns during release
review, then remove the command output before committing. 🧯

---

## 📜 Citation

```bibtex
@misc{graphmeta2026,
  title        = {Can We Catch Agent Teams Going off Track Without an Oracle?},
  author       = {GraphMeta Authors},
  year         = {2026},
  howpublished = {Software and dataset}
}
```

---

## 🌟 Star History

If this repository helps your research, a ⭐ is always appreciated. It makes the
artifact easier to discover and gives the project a tiny boost of academic
sunlight. ✨

<p align="center">
  <b>🕸️ Build graphs. 🧬 Test metamorphically. 🚨 Catch MAS anomalies. 🌌</b>
</p>
