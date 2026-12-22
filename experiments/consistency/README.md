# GraphMeta | Self-consistency, event alignment and intervention replay

This exploratory extension keeps the published SSDE weights, results and split intact. The runnable add-on is in `graphmeta/src/graphmeta/models/aligned_ssde.py`. Release data are relative to `graphmeta-bench/data/consistency/`. The new heads apply to the v25 legacy feature schema. The browser study uses a separate screenshot model.

## Offline use

From the extracted `graphmeta` directory, use Python 3.11 and the pinned CPU replay dependencies. Keep the adjacent `graphmeta-bench` directory. Only open trusted archives. The inherited PyG graph files use Python pickle. The full offline archive includes SHA256SUMS. The dataset lists supplement digests in data/consistency/SHA256SUMS relative to data/.

```sh
python -m pip install -r requirements-replay.txt
python experiments/consistency/verify.py
python experiments/consistency/predict.py --index 0
python experiments/consistency/reference_controls.py
```

The verifier checks original graph hashes, 383 paired predictions, 404 self pairs, recovered labels, 567 edited graphs, 60 clean and 240 post-action images, cross-model scores, response rankings, recorded outputs and intervention prefixes. It uses no generation service. The numeric records allow offline checks of rankings and outcomes. They cannot authenticate the provider or regenerate private response text. Model, graph and artifact hashes tie the records to the local originals.

To refit, work in a copy because the commands replace the add-on weights and summaries in that copy. Frozen base weights and calibrated heads are `graphmeta-bench/data/version_transfer/v25/ssde.pt` and `graphmeta-bench/data/consistency/model/aligned.pt`. The calibrated head SHA-256 is `7c3754abcb1230f177a8a256d1830325d4040f47753afc4bf42736b290d312da`. Byte equality was verified on the reference machine. Other environments may serialize tensors differently.

```sh
python experiments/consistency/train.py
python experiments/consistency/calibrate.py
python experiments/consistency/verify.py
```

## Matched reference and endpoint controls

Table 7D compares three analyzer families with paired and follow-up-only inputs. Each input condition has its own validation threshold. For the encoder both slots receive the follow-up in the single-run fit, including during training. This uses the unconstrained base encoder throughout. The paired fit agrees with Table 7A on every validation and test decision. Table 5B and C restrict exit and file rules to executed runs. The file rule checks presence of both nonempty files. The local outcome additionally requires valid nonempty JSON and zero exit.

The lightweight fits in `reference_controls.py` use training data only. The command replays both supplied encoder refits, recomputes validation cutoffs for the linear fits, and compares every held-out decision. To train fresh encoders, choose an empty scratch directory.

~~~sh
python experiments/consistency/refit_control.py follow scratch
python experiments/consistency/refit_control.py paired scratch
python experiments/consistency/reference_controls.py --directory scratch
~~~

The `control_fit/` directory contains both checkpoints, predictions, cutoffs, matched outcomes and aggregate scores. The per-case key is a graph path for the primary split and an attempt ID for the local cohort. The 24 new runs never contribute to any training or validation set.

## Identical graphs and edit sites

The frozen anomaly logit s is replaced by −log(exp(−s) + exp(−L)), where L is the threshold logit minus a positive margin plus a nonnegative weighted sum of log-scaled graph differences. Zero distance caps the probability at 0.039151, below the original threshold 0.121040415. Each nonempty identical pair with finite features has zero aligned distance. The function can only decrease a score. This constraint targets disagreement between runs. A bad reference paired with an identical bad follow-up must also pass this check.

The Hungarian assignment aligns events of the same type with explicit insertion and deletion options. Content, embedding, time and position distances feed a supervised event ranker. Source and follow-up indices start at zero. A link of −1 denotes a new event. `model/sites_{train,val,test}.json` gives changed follow-up positions, missing source positions and the provenance map for each injected pair. The private-log reconstruction validates each trace against the released graph. The offline training path reads the identical numeric labels. The split contains 107/23/21 disjoint tasks. Event training uses 963 injected and 321 benign pairs with 2,824 positives among 11,417 events. The validation split contains 207 injections.

The first constrained head removed 20/21 reference self-alarms but lost two detections. After observing that outcome we introduced a train-only slope projection. It bounds score shrinkage on distinct training pairs to 0.01 logits. Validation balanced accuracy rose from 0.978605 to 0.985714 and log loss fell from 0.074732 to 0.065177. This development history makes the final test comparison exploratory. The calibrated heads preserve every published decision on 383 pairs (189 TP, 190 TN, 1 FP, 3 FN). There were 0/21 reference and 0/383 follow-up self-alarms. Among 131 observed pairs, two of three failures are detected. No result here replaces the original paper tables.

The first-ranked event hits an edited position on 189/189 controlled injections, including 60/60 single edits. Detection and a first-ranked hit co-occur on 187/189 and 58/60 respectively. A simple nearest-feature novelty baseline also hits 60/60 single edits. Original attention hits 26/60. The complete alignment agrees on 1,737/1,756 follow-up indices. Unmatched source events do not receive follow-up scores.

`event_rollback.py` substitutes the aligned source event or removes a predicted insertion and rebuilds positions and edges. The top-one arm restores all 60 single-edit graphs. The second-ranked arm changes none of them. On the remaining 129, top-one clears 7 alarms while restoring zero graphs. Joint edits with site score ≥ 0.5 restore 110/129. The rule abstains on the 19 cases with missing source events. These are controlled replay results. Only use the set policy on controlled traces with a valid reference. All 128 observed successful pairs had at least one site score ≥ 0.5, underlining that a changed event alone cannot establish failure. The default proposal function requires a pair alarm and withholds suggestions on all 128. Conditional edit evaluation explicitly bypasses this gate. Detection plus full restoration succeeds for 168/189 injected pairs.

## Observed workflows and interventions

The first four test tasks in the existing matched plan each use MR0, MR1 and MR4. The two local Ollama models are Qwen3 4B and Granite 3.3 2B. Each three-round MetaGPT run has its own workspace. The success contract requires exit code zero, nonempty design JSON and Markdown, and a parseable nonempty JSON design. The contract does not evaluate design quality or software functionality.

| Model | Delivered | Missing deliverable | Shared-reference alarms on missing / delivered | Within-model eligible pairs |
|---|---:|---:|---|---:|
| Qwen3 4B | 12 | 0 | N/A, 0/12 | 8 |
| Granite 3.3 2B | 4 | 8 | 8/8, 0/4 | 2 |

All eight incomplete runs exited with code zero. The shared reference is the frozen historical MiMo v2.5 source from the same issue. Full-run graphs contain post-execution evidence, including errors and artifacts. One Granite MR0 succeeded, so only two within-model comparisons were eligible. This endpoint differs from the screened runtime-failure task. Issues are shared across conditions, and all incomplete cases come from one family. The results cannot establish general transfer to unseen models.

One Granite run completed after natural parsing retries. An initial Qwen request with a transport error was retained as an excluded attempt, with a separate clean rerun. A nonfatal directory rename warning on another Qwen run was reviewed against files, valid JSON, request records and exit status. All original receipts remain local. The 24 included trajectories record 92 completed local calls with 122,766 prompt tokens and 47,030 generated tokens. All 57 attempts including controls contain 145 noncached response records. Missing transport responses are excluded from token totals.

For the eight failures, a separate response graph contains one assistant answer per event and no validation labels. It uses a successful same-issue Qwen MR0 reference. Turn numbers are one-based. The ranker matches the first turn of the terminal repeated prompt on 2/8 cases and any turn in that group on 7/8. The repeated prompt is a log diagnostic. It is observable after execution and is an imperfect proxy for the origin of a fault.

| Action on the eight incomplete runs | Deliveries |
|---|---:|
| Replay all recorded answers in a new workspace | 0/8 |
| Regenerate at the predicted turn without a schema | 1/8 |
| Require the output schema at the predicted turn | 6/8 |
| Require it at the first turn of the terminal retry group | 6/8 |

The two constrained turn selections coincide on two cases and reuse the same branch there. The prefix is identical up to the selected answer. The constrained request uses the same prompt, model and seed with a JSON schema and the framework's content delimiters. A plain retry reuses any later answer whose request hash still matches. Schema arms continue with live inference. The comparison measures the replay policies, including subsequent calls. Five pairs recovered only under the ranked schema policy, one recovered in both, and two remained incomplete. The latter two exposed a new design failure after a requirements handoff. In the diagnostic branch, a second constrained call at the new failure recovered both. This conditional rescue is reported separately. Multiple interventions can recover the same output, so these results do not identify a unique causal turn.

## Browser replay

The archived QA and Coder decisions are applied in a local browser across 15 tasks and 60 held-out variations. A pre-review, out-of-fold visual score triggers RESTORE, otherwise the recorded decision is kept. Of 12 unresolved cases the recorded and placebo arms recover 0, the policy recovers 11, and unconditional restoration recovers 12. The existing metric requires zero pixels with luminance of the absolute RGB difference ≥ 12. Exact decoded RGB agreement is 8/12 under the policy and 9/12 under unconditional restoration. Among 30 normal cases, the policy requests two unnecessary resets and degrades zero pages by the existing metric. This replay uses the earlier visual model and a controlled rendering intervention. It makes no new agent calls.

## Files and private replication

- `model/aligned_predictions.json`, `model/rollbacks.json` and `model/rollback_graphs.pt` contain pair-level results and reconstructed tensors.
- `cross.json`, `cross_graphs.pt` and `cross_summary.json` contain natural run decisions, numeric PyG fields and model-specific denominators.
- `ledger.json` records model fingerprints, attempt IDs, prompt and answer hashes, artifact hashes, intervention flags, token counts and statuses. `interventions.json` joins the arms by attempt. `intervention_summary.json` contains paired counts.
- `browser/` contains baseline images, action images, hashes, per-case scores and both recovery metrics.
- The local-only collection scripts require the matched task manifests, historical private master logs for fresh reconstruction, cached UniXcoder weights, MetaGPT 0.8.1, Ollama 0.22.0, Transformers 5.8.0 and the original browser assets for fresh rendering. Playwright 1.59.0 was used. Both backends used seed 42, temperature 0, context 12,288 and an output limit of 4,096. Thinking was disabled for Qwen. Actual model outputs can vary despite a fixed seed.
- Local collection sequence in a new working copy is `local_runs.py qwen`, `local_runs.py granite`, `handoff.py granite`, `cross.py`, `ranked.py`, then `receipts.py`. Infrastructure failures require a separate attempt via `capture(backend, index, repeat=True)`. Existing results stay immutable. Run `rollback.py` or `browser_recovery.py` only with the corresponding private archives. The package omits raw messages, logs, workspaces, prompts and generated design files.
