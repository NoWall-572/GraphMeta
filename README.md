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
  <img alt="MAS" src="https://img.shields.io/badge/MAS-MetaGPT%20%7C%20ChatDev%20%7C%20AutoGen-blue?style=for-the-badge"/>
</p>

> 🚀 **GraphMeta** is a research prototype for detecting abnormal behavior in
> multi-agent software engineering systems without requiring a hand-written
> oracle. It converts source and metamorphic follow-up executions into paired
> interaction graphs, then learns anomaly signals from semantic, structural,
> temporal, visual, and state-level differences.

---

## ✨ What Makes GraphMeta Special?

| 🧠 Capability                              | 🌟 What It Does                                                                         |
| ------------------------------------------ | --------------------------------------------------------------------------------------- |
| 🧬**Metamorphic testing**            | Builds source/follow-up execution pairs instead of relying on brittle expected outputs. |
| 🕸️**Dynamic heterogeneous graphs** | Represents agents, messages, tools, actions, observations, states, and temporal edges.  |
| 🔎**Semantic anomaly awareness**     | Encodes message content, action arguments, stdout/state text, and multimodal context.   |
| 🧪**Benchmark construction**         | Supports normal MR pairs plus synthetic anomalies for controlled evaluation.            |
| 🤖**Multi-framework coverage**       | Works with MetaGPT, ChatDev, and lightweight AutoGen dual-agent traces.                 |
| 📊**Paper-ready experiments**        | Includes scripts for graph building, splits, baselines, ablations, and reports.         |

---

## 🧭 Quick Links

- 📦 **Code repository:** this GitHub repo
- 🤗 **Dataset repository:**  [huggingface.co/datasets/NoWall-572/graphmeta-bench](https://huggingface.co/datasets/NoWall-572/graphmeta-bench)
- 📄 **Paper:** coming soon / anonymous submission
- 🔐 **Security policy:** [`SECURITY.md`](SECURITY.md)
- 🧾 **Citation metadata:** [`CITATION.cff`](CITATION.cff)
- ⚙️ **Default config:** [`configs/default.yaml`](configs/default.yaml)

> 📝 Replace `<ORG_OR_USER>` with the final anonymous or public organization
> before release.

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

This GitHub repository is **code-only** by design. The benchmark data is hosted
separately on HuggingFace so that the code stays lightweight, reviewable, and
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
- 🔑 API keys, provider endpoints, or local absolute paths
- 🐍 Virtual environments such as `.venv/`, `.conda/`, `.conda_chatdev312/`

---

## 🤗 GraphMeta-Bench Dataset Snapshot

The released dataset should live in the companion HuggingFace dataset repo.
The current prepared snapshot contains:

| 📊 Item                    |                                               🔢 Value |
| -------------------------- | -----------------------------------------------------: |
| 🕸️ Graph pairs           |                                                  3,040 |
| 🧩 Task IDs                |                                                    159 |
| 🤖 MAS platforms           |                              MetaGPT, ChatDev, AutoGen |
| 🚨 Anomaly labels          |                                                  1,634 |
| ✅ Normal labels           |                                                  1,406 |
| 🔁 Real normal MR pairs    |                                                    946 |
| 🧨 Synthetic anomaly pairs |                                                  1,584 |
| 🧠 Node feature dimensions | 245 structural/semantic features + text/vision streams |
| 🧬 Metamorphic relations   |                                                MR0-MR8 |
| 🧯 Synthetic anomaly types |                             18 types across 8 families |

Expected dataset layout after download:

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

## 🧪 Reproducing Benchmark Reports

After downloading the HuggingFace dataset into `data/`, run:

```bash
python scripts/report_benchmark.py --graphs-dir data/graphs --output-json data/output/benchmark_report.json --output-md data/output/benchmark_report.md
python scripts/create_graph_splits.py --graphs-dir data/graphs --output data/output/splits/default_split.json --seed 42
python scripts/evaluate_baselines.py --graphs-dir data/graphs --split-file data/output/splits/default_split.json
python scripts/train_eval.py --config configs/default.yaml --split-file data/output/splits/default_split.json --loss bce
```

To regenerate graph pairs from released traces:

```bash
python scripts/build_graph_pairs.py --config configs/default.yaml
```

<details>
<summary>🧰 Common workflow cheatsheet</summary>

```bash
# 1. Build graph pairs from traces
python scripts/build_graph_pairs.py --config configs/default.yaml

# 2. Refresh benchmark statistics
python scripts/report_benchmark.py --graphs-dir data/graphs --output-json data/output/benchmark_report.json --output-md data/output/benchmark_report.md

# 3. Create a task-disjoint split
python scripts/create_graph_splits.py --graphs-dir data/graphs --output data/output/splits/default_split.json --seed 42

# 4. Run non-GNN baselines
python scripts/evaluate_baselines.py --graphs-dir data/graphs --split-file data/output/splits/default_split.json

# 5. Train/evaluate GraphMeta
python scripts/train_eval.py --config configs/default.yaml --split-file data/output/splits/default_split.json --loss bce
```

</details>

---

## 🧬 Metamorphic Relations

GraphMeta-Bench combines source traces, normal follow-up traces, and anomaly
injections. The core MR families include:

| 🧬 MR | 📝 Intent                                   |
| ----- | ------------------------------------------- |
| MR0   | Source / reference execution                |
| MR1   | Noise-tolerant input variation              |
| MR2   | Constraint-preserving task variation        |
| MR3   | Observer / instrumentation variation        |
| MR4   | Role alias transformation                   |
| MR5   | Prompt paraphrase transformation            |
| MR6   | Style transfer transformation               |
| MR7   | Viewport reset for multimodal UI tasks      |
| MR8   | Initial state shift for multimodal UI tasks |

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
│       ├── runners/
│       ├── synthetic/
│       └── ...
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

---

## 🤖 Supported Multi-Agent Systems

| Framework    | Role in GraphMeta-Bench                  | Notes                                       |
| ------------ | ---------------------------------------- | ------------------------------------------- |
| 🧠 MetaGPT   | Main source of scalable SWE traces       | Fast enough for broader MR expansion        |
| 🏗️ ChatDev | Representative complementary traces      | Used sparingly because full runs are slower |
| 👁️ AutoGen | Lightweight multimodal dual-agent traces | Coder + Visual QA architecture              |

---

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
