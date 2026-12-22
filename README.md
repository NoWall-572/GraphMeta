# 🌌 GraphMeta

<p align="center">
  <b>Can We Catch Software Agent Teams Going Off Track? A Metamorphic Testing Approach</b><br/>
  <i>Paired execution graphs for software agent teams</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/Code%20License-MIT-green?style=for-the-badge"/>
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img alt="Graph ML" src="https://img.shields.io/badge/Graph%20ML-SSDE-purple?style=for-the-badge"/>
  <img alt="MAS" src="https://img.shields.io/badge/ISSTA-MetaGPT-blue?style=for-the-badge"/>
</p>

GraphMeta compares a completed reference run and a follow-up run for the same issue. It ranks deviations for review using paired interaction graphs.

Download [data.zip](https://huggingface.co/datasets/NoWall-572/graphmeta-bench/resolve/main/data.zip) from [GraphMeta-Bench](https://huggingface.co/datasets/NoWall-572/graphmeta-bench) and extract it into an empty sibling directory named graphmeta-bench. The archive includes the [frozen SSDE checkpoint](https://huggingface.co/datasets/NoWall-572/graphmeta-bench/resolve/main/data/version_transfer/v25/ssde.pt).

## Reference controls and intervention replay

The paired encoder refit misses 4 cases versus 16 with the follow-up alone on the same 383 pairs (Table 7D). The frozen checkpoint reproduces Table 4. The separate consistency head removes self-alarms on 404 identical pairs. In a four-issue study all 24 workflows exit normally. Checking for missing files finds all eight incomplete deliveries. A format constraint at the ranked turn restores six, compared with one for a plain retry. These eight failures all come from Granite. We keep delivery separate from the original runtime labels.

See [matched controls and replay](RESULTS.md#reference-controls-and-replay) for the denominators and commands. With Python 3.11, run these commands in the code repository after extracting the dataset into the sibling directory graphmeta-bench.

~~~sh
python -m pip install -r requirements-replay.txt
python experiments/evidence_checks/verify.py
python experiments/consistency/verify.py
python experiments/consistency/reference_controls.py
~~~

## How to read the results

* **Detection.** The 151 MetaGPT issues yield 1,959 training, 420 validation and 383 test pairs. Of 2,762 pairs, 950 compare observed runs, 1,359 contain injected anomalies and 453 contain benign edits. SSDE ties pooled text and tabular on test BA and F1. It flags 187 of 189 injections and two of three observed timeouts, all on Django #10097. It flags one benign edit and none of 128 recorded completions. A completion describes workflow status. The log audit flags potential overlap affecting 43 test pairs.
* **Components.** On MetaGPT the image channel falls back to state features. Removing the raw summary increases misses in both refit settings. Matching has mixed effects and removing DTW leaves BA unchanged. The 320-pair control excludes benign edits and uses separate fits.
* **Browser evidence.** A separate live two-role AutoGen study covers 15 Grommet tasks, 75 screenshots and 60 controlled display pairs. Table 7B and 7C use this same cohort. Before review, matched pairs differ only in the images available to the detector. Local image features alone match the extended model. After review, removing direct image input improves the held-out fault count from 5/6 to 6/6 with two false alarms in each fit. Historical AutoGen fixtures and ChatDev are outside both studies.
* **Attribution.** Table 9 counts 136/189 top-ranked compatible event types on injections. A type match cannot identify a unique causal step. Table 10 independently evaluates exact agent and step choices on 184 Who&When failures. See [RESULTS.md](RESULTS.md) for all counts and the matching rule.
* **Transfer.** Figure 5 holds out anomaly families for lightweight models. The separate two-task MiMo version pilot has four successful comparisons per version. Failure recall across versions remains unknown.

## Verify the stored results

Run these commands from the code directory with Python 3.10 or later. The argument is the dataset directory containing data/. Keep the published splits. These six checks use only the standard library and make no network requests.

~~~sh
python scripts/verify_release.py ../graphmeta-bench
python scripts/verify_literature.py ../graphmeta-bench
python scripts/verify_recent.py ../graphmeta-bench
python scripts/verify_screened.py ../graphmeta-bench
python scripts/verify_whowhen.py ../graphmeta-bench
python experiments/visual_local/verify_local.py ../graphmeta-bench
~~~

They cover the main scores and checksums, five paired literature adaptations, ten refits, event rankings, family holdouts, bootstrap draws, exact attribution and the local visual comparison. The separate screenshot check below uses Pillow.

## Replay the frozen SSDE on CPU

Use a fresh Python 3.11 environment. Install the replay dependencies once. Both commands after installation work offline with the official files. They require no training, API key, external encoder or GPU.

~~~sh
python -m pip install -r requirements-replay.txt
python scripts/replay_primary.py ../graphmeta-bench
python experiments/visual/verify.py ../graphmeta-bench
~~~

The main weights are in data/version_transfer/v25/ssde.pt (SHA-256 b9d134a10541a9cb39b414631512f532b5b6038f731cb12e29dcdae6fdffd825). Use only trusted graph files. The replay checks the graph inventory, split, stored predictions and weights before loading, then uses the saved validation threshold 0.12104041501879692. Expect 2,762 comparisons with zero changed decisions and a maximum absolute probability difference at most 0.00001. The 383 test pairs yield BA 0.9896, F1 0.9895, ROC AUC 0.9997 and AP 0.9997. Add --report replay.json to the replay command to save a new report. The checkpoint belongs to Table 4. Table 7A compares separately refitted encoders.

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
    H --> J[🧭 Event type ranking]
```

### Paired literature baselines

Table 4 compares five paired adaptations on the same 383 test pairs as SSDE. Balanced accuracy is 0.9740 for Agent FSM, 0.9661 for MIDLog, 0.9036 for MotifCAR-style, 0.7045 for LogSD-style and 0.5398 for GLADPro. MIDLog catches all three recorded timeouts with no false alerts on the recorded completions. All timeouts come from the same issue. See [the comparison and control](RESULTS.md#paired-literature-baselines) and the [offline evaluation instructions](experiments/version_transfer/README.md).

## 🤗 GraphMeta-Bench dataset layout

| Directory within data/version_transfer | Contents |
| --- | --- |
| v25/graphs | Primary manifest and 2,762 graph pairs |
| v25 | Frozen SSDE weights, metrics, saved predictions, fixed split, eligibility and baseline tables |
| audit | Per-trace checks, per-pair lineage, timing flags and tensor summary |
| historical | Diagnostics from the original collection and flags for its old test pool |
| external | Independent attribution reports |
| v26 | Redacted receipts, a supplementary manifest and saved predictions for two tasks |

Only the primary manifest has corresponding tensors in the package.

## Additional workflows

For optional refits and data preparation, see [the offline protocol](experiments/version_transfer/README.md). The [browser study](experiments/visual/README.md) and [local visual comparison](experiments/visual_local/README.md) describe how the same screenshots were used before and after review. Collection scripts can call external providers. All verification commands above use recorded data.

## Optional development installation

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

Use environment variables for new collection only. Keep provider credentials out of version control.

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

## 📜 Citation

```bibtex
@misc{graphmeta2026,
  title        = {Can We Catch Software Agent Teams Going Off Track? A Metamorphic Testing Approach},
  author       = {GraphMeta Authors},
  year         = {2026},
  howpublished = {Software and dataset}
}
```

---

[Security policy](SECURITY.md) · [Citation metadata](CITATION.cff)


[Reference controls and replay](experiments/consistency/README.md) · [Evidence checks](experiments/evidence_checks/README.md)
