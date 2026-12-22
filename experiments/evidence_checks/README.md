# GraphMeta evidence checks

Run from graphmeta/ with Python 3.11. This supplement uses the same predictions, task assignments and weights as the manuscript. The adjacent graphmeta-bench/ directory contains the frozen dataset. The commands below make no external model calls.

~~~sh
python -B experiments/evidence_checks/verify.py
python -B scripts/verify_whowhen.py ../graphmeta-bench
python -B scripts/verify_release.py ../graphmeta-bench
~~~

These checks use Python's standard library. To run inference, install the pinned replay dependencies in a separate environment and use trusted tensors. PyG graph files use pickle. Only use files from a trusted source.

~~~sh
python -m pip install -r requirements-replay.txt
python -B scripts/replay_primary.py ../graphmeta-bench
python -B experiments/evidence_checks/check_controls.py
~~~

The optional unseen.py utility reports results for each held-out backend separately and accepts multiple local batch folders. Each needs graphs/graph_manifest.jsonl plus trusted graph tensors under graphs/. Use the same graph construction, matched conditions and task assignments. Check provider evidence, ledger, prompt hashes, run boundaries and outcome labels before importing a batch. Model strings alone cannot authenticate a collection. A missing observed positive yields undefined recall. Each version needs independent validation across issues with failures as well as completions.

## Evidence in ../graphmeta-bench/data/evidence_checks/

* module_tests.csv and module_disagreements.csv compare full refits against the four ablations using the published thresholds. For each issue we swap all predictions together. The exact two-sided reference distribution enumerates sign changes in the per-issue balanced accuracy difference, holding the overall class counts fixed. The same 500 issue draws give descriptive percentile intervals for MetaGPT. Holm adjustment covers twelve comparisons in Table 7 A and B. The tests assume exchangeability within issues under the null and condition on the fitted models. Paired bootstrap intervals are unadjusted. These are exploratory diagnostics.
* browser_rotation.csv compares the same 60 task-held-out decisions in both timing conditions. The rotating folds share training data. Treat the counts descriptively.
* joint_cases.csv intersects exact name and step hits for each of 184 labeled interactions. The names are predictions after the original candidate extraction. The supervision comparison uses full equality. No training label changed in 4,092 candidates. Separate heads can return an agent and a step that did not co-occur.
* sites.jsonl uses zero-based follow-up positions in timestamp order. Source positions are recorded separately and null denotes insertion. We retained object identity through each original edit and cross-checked reconstructed node features, times and edges against archived graphs. The 60 single edits have exactly one inserted or modified event and zero deleted source events. Cases with many targets count any changed follow-up node as a hit. Deleted source events cannot be selected. A position tie goes to the earliest event.
* site_summary.json and by_operator.json cover all cases, including missed alarms. The novelty comparison uses squared distance to the nearest reference vector after removing time and index features. A binary payload change alone also fires on every recorded completion. The deletion comparison removes one event at a time, rebuilds the graph with cached embeddings and ranks by the drop in the frozen logit. We define spread as zero for a singleton graph, preserving sample standard deviation for larger graphs. Deletion can change length, order, edges and meaning. Only exact reversal of the original edit restores the reference.
* controls.csv, matched_controls.csv and matched_version.csv distinguish reference self-comparisons, within-reference benign controls, observed completions and failures, and model versions. Identity inputs are outside the original training and test distributions. Interpret these as sensitivity checks on classifier outputs. They cannot establish which intervention would repair the original agent run.
* trace_sites.py and inventory.py require original private traces or third-party attribution records to reconstruct provenance. These inputs are excluded. The self-contained verifier recomputes results from the exported indices, numerical scores, hashes and archived predictions. check_controls.py independently replays one identity input per reference. The public comparison dataset omits pilot tensors. The public verifier compares 28 matched pilot decisions. Fresh pilot inference requires locally held tensors.
