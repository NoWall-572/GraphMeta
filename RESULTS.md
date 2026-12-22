# GraphMeta results for the ISSTA manuscript

**Can We Catch Software Agent Teams Going Off Track? A Metamorphic Testing Approach**

The primary evaluation uses the screened MiMo V2.5 Pro MetaGPT cohort. A reference is the comparison anchor and may have been collected later. A model accounting marker supports use of the model path. Only the separate MiMo V2.6 Pro pilot has per-request gateway receipts.

## Reference controls and replay

The primary checkpoint and the extension answer separate questions. The former reproduces Table 4. The constrained score and supervised ranker use a separate checkpoint. Use Python 3.11 with the dataset extracted beside the repository as `../graphmeta-bench/data/`. All commands below run without generation providers.

~~~sh
python -m pip install -r requirements-replay.txt
python experiments/evidence_checks/verify.py
python experiments/consistency/verify.py
python experiments/consistency/reference_controls.py
python experiments/consistency/predict.py --index 0
~~~

### What does a reference add?

| Analyzer on 383 pairs | Follow-up only BA | Paired BA | Follow-up only FP / FN | Paired FP / FN |
|---|---:|---:|---:|---:|
| Pooled text | 0.8591 | 0.9896 | 19 / 35 | 1 / 3 |
| Tabular | 0.8670 | 0.9896 | 16 / 35 | 1 / 3 |
| SSDE refit | 0.9557 | 0.9870 | 1 / 16 | 1 / 4 |

Table 7D uses the same 107/23/21 task split and separate validation cutoffs. Both input slots contain the follow-up for the single-run encoder. The base paired refit reproduces all 803 validation and test decisions of Table 7A. Its threshold is 0.1825613. The frozen Table 4 encoder uses 0.1210404. Holding out the 43 test pairs flagged for shared log messages leaves 340 pairs with frozen BA 0.9912. The training data are unchanged in this sensitivity check.

| Executed workflows | Nonzero exit | Missing design file | Model |
|---|---|---|---|
| 131 primary observations, three timeouts | 3/3 | 3/3 | Frozen SSDE catches 2/3 |
| 24 new runs with eight incomplete deliveries | 0/8 | 8/8 | Constrained SSDE catches 8/8 |

These rules and model rows have zero false alarms on the respective 128 and 16 completions. Across all 950 retained observations a nonzero exit reproduces every runtime label by construction. Missing files identify 15 of 16 failures. Neither rule assigns a label to a synthetic edit. A missing design in an isolated local workspace is a separate endpoint from an archived runtime failure. The delivery contract requires two nonempty files, a nonempty parseable JSON design and zero exit. It does not certify correct contents.

### Which events can be reversed?

The unmodified detector alarms on 20/21 distinct reference self-pairs. A learned bound on the frozen logit removes all 21 reference and 383 follow-up self-alarms. A train-only slope adjustment was developed after examining two additional misses in the first constrained fit. The exploratory final fit leaves all 383 primary decisions unchanged. A supervised ranker and raw novelty both recover 60/60 single-edit positions. Original attention recovers 26/60. Detection followed by joint rollback restores 168/189 controlled graphs, with exact equality of recorded tensors. The 19 cases with missing source events trigger abstention. Independent attribution labels in Table 10 are separate. The supervised Who&When head matches both agent and step on 5/58 hand-crafted and 41/126 algorithm-generated logs.

### Does a selected retry restore delivery?

The 24 additional three-round MetaGPT runs span four issues, three conditions and two local model families. Qwen3 4B delivers 12/12 and Granite 3.3 2B delivers 4/12. All 24 exit with status zero. The complete-run detector uses a shared MiMo V2.5 reference for each issue. On these new runs the matched base encoder refits identify 3/8 failures with the follow-up alone and 8/8 with the reference. The response ranker uses a successful same-issue Qwen original run. It selects a response in the final retry group 7/8 times and the first request of that group 2/8 times. Replaying recorded responses restores 0/8, plain retry restores 1/8 and requiring the expected format at the ranked response restores 6/8. Two additional interventions in the diagnostic branch restore two subsequent design failures. Format and retry policies differ in later calls. The endpoint does not identify a unique causal turn. Failure recall in other families remains open.

On a separate browser replay the pre-review local policy restores 11/12 previously unresolved displays under the original pixel tolerance and 8/12 exactly. Always resetting restores 12/12 and 9/12 exactly. The policy requests two unnecessary resets on 30 intact follow-ups, versus 30 for always resetting.

The numerical evidence is in `data/consistency/` and `data/evidence_checks/` of the dataset. See `experiments/consistency/README.md` in the code repository for single-pair inference, refitting, outcome definitions and the scope of private collection scripts.


## What the labels measure

The 151 issue IDs split into 107 training, 23 validation and 21 test tasks. All observed executions use a three-round MetaGPT design workflow. A zero exit must have nonempty JSON and Markdown design files. The 16 recorded failures comprise 14 timeouts and two other nonzero exits. A timeout stays positive even if some files exist. No label certifies a correct patch. A recovery can still have a negative final label. MR0 defines references only.

| Split | Completed | Runtime failure | Injected | Benign edit | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 666 | 9 | 963 | 321 | 1,959 |
| Validation | 140 | 4 | 207 | 69 | 420 |
| Test | 128 | 3 | 189 | 63 | 383 |
| Total | 934 | 16 | 1,359 | 453 | 2,762 |

The 950 observed comparisons use 151 references and 950 distinct follow-ups. MR1–MR6 change prompt text. MR7 and MR8 share the reference prompt and have no verified environment intervention. They count as repeated runs. Each reference also supplies nine injected anomalies and three benign edits selected by deterministic task-dependent hashes. The records contain no screenshot input for the retained workflow. The auxiliary channel uses fallback state features.

## Reading the results

| SSDE test population | TP | TN | FP | FN | Balanced accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 383 pairs | 189 | 190 | 1 | 3 | 0.9896 | 0.9895 |
| 131 observed pairs | 2 | 128 | 0 | 1 | 0.8333 | 0.8000 |
| 252 controlled pairs | 187 | 62 | 1 | 2 | 0.9868 | 0.9920 |

All observed test positives are from Django #10097. SSDE detected the noise and role-alias timeouts and missed the restatement timeout. The threshold is 0.12104041501879692 from validation epoch six. Both pooled text and tabular baselines obtain the same full-test confusion counts. The pooled text row corresponds to sequence_text_only in the stored baseline results. The 320-pair control drops generated benign edits and still includes injected positives. No primary SSDE result is reported for this control.

## Paired literature baselines

The LogSD-style and MotifCAR-style classifiers use the same frozen primary pairs as SSDE. These adaptations use 17 event-frequency features and 248 motif and context features, respectively, with class-balanced logistic regression. Both omit explicit marker columns. They implement feature designs inspired by the papers and do not reproduce their full models.

Agent FSM uses transition and state features with boosted trees. MIDLog ranks windows of aligned events with bag-level supervision. GLADPro fits two prototypes to graph unions from the 987 negative training pairs. All three select cutoffs on the same 420 validation pairs. Their results cover the primary comparison only.

| Test split | Method | BA | F1 | AUC | AP | TP | TN | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 383 primary | LogSD-style | 0.7045 | 0.7494 | 0.7331 | 0.6978 | 169 | 101 | 90 | 23 |
| 383 primary | MotifCAR-style | 0.9036 | 0.8934 | 0.9284 | 0.9184 | 155 | 191 | 0 | 37 |
| 383 primary | Agent FSM | 0.9740 | 0.9733 | 0.9971 | 0.9978 | 182 | 191 | 0 | 10 |
| 383 primary | MIDLog | 0.9661 | 0.9650 | 0.9475 | 0.9698 | 179 | 191 | 0 | 13 |
| 383 primary | GLADPro | 0.5398 | 0.6318 | 0.5491 | 0.5451 | 151 | 56 | 135 | 41 |
| 320 control | LogSD-style | 0.9518 | 0.9608 | 0.9869 | 0.9928 | 184 | 121 | 7 | 8 |
| 320 control | MotifCAR-style | 0.9036 | 0.8934 | 0.9036 | 0.9229 | 155 | 128 | 0 | 37 |

On the 131 observed pairs within the primary split, SSDE catches two timeouts with no false alarms. LogSD-style catches one and flags 39 completions. MotifCAR-style catches none and flags no completions. All three timeouts come from Django #10097. The other 51 false alarms for LogSD-style are benign edits.

MIDLog catches all three recorded timeouts without flagging any of the 128 completed runs. It detects 176 of 189 injections, compared to 187 for SSDE. Agent FSM detects 182 injections but misses all three timeouts. GLADPro catches the three timeouts and flags 90 completions and 45 benign edits. These results describe paired implementations with different supervision. The observed failures come from a single issue.

The control removes benign edits from training, validation and test. Each of the two logistic baselines is fit again on 1,638 pairs and its threshold reselected on 351 validation pairs. Both miss the three timeouts in the control. The archived 446-pair comparison is separate.

## Diagnostics on the screened split

Tables 7A and 7D, Tables 8–9 and Figure 5 use the same 21 test issues as Table 4. The 383-pair primary detector remains frozen at threshold 0.1210404150. The full refit alongside the four ablations reaches BA 0.9870 with one additional miss at threshold 0.1825612858. The ablation comparison uses the refit as its reference. Removing the raw summary increases misses from 4 to 16 with benign edits and from 1 to 14 without them. Without cross-graph matching, BA reaches 0.9922 on the 383 pairs and 0.9883 on the 320-pair control. Removing DTW leaves BA unchanged in both settings. The refits do not establish that every module is necessary.

The frozen model ranks a compatible event type first for 136 of 189 injections. This test cannot identify a unique causal event. When a family is held out, pooled text and tabular each catch 163 of 189 injections in total, including one of 13 social anomalies. The 500 issue-level bootstrap draws give a BA interval of [0.9795, 0.9974]. The older 40-pair judge comparison has only nine pairs in the screened test set and is retained solely as a historical record. Table 10 now reports independent attribution.

## Exact attribution on Who&When

Table 10 evaluates two targets independently on known failures. Compare full case-sensitive agent names after trimming surrounding whitespace, retaining role suffixes. Compare complete integer step numbers, including zero. Predicting step 24 for step 4 is a miss. The frequency row uses each entire subset. The supervised head uses held-out predictions in five folds. No SSDE attention scores enter this table.

| Rule | Agent / 58 hand-crafted | Step / 58 | Agent / 126 algorithm-generated | Step / 126 |
| --- | ---: | ---: | ---: | ---: |
| Most frequent label | 33 | 9 | 18 | 34 |
| Symptom score | 20 | 9 | 32 | 21 |
| Role heuristic | 36 | 12 | 62 | 21 |
| Supervised head | 36 | 9 | 79 | 51 |

The role heuristic and the supervised head tie on agent matches in the hand-crafted subset. The frequency row describes label concentration. Independent agent and step counts do not measure joint success.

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

## Evidence map

All paths below are relative to data/version_transfer in the dataset.

| Paper material | Files |
| --- | --- |
| Screening and label definitions | v25/eligibility.csv, audit/trace_audit.csv, audit/pair_audit.csv, audit/audit_summary.json |
| Pair assignments, relations and families | v25/graphs/graph_manifest.jsonl, v25/splits.json, v25/cohort.json |
| Main weights, comparisons and errors | v25/ssde.pt, v25/results.json, v25/baselines.json, v25/predictions.jsonl, comparison.json |
| Graph dimensions and node counts | audit/tensor_audit.json |
| Agent FSM, MIDLog and GLADPro on the primary split | v25/recent_baselines.md, v25/recent_results.json, v25/recent_predictions.jsonl |
| LogSD-style and MotifCAR-style with control | v25/literature_baseline_report.json, v25/literature_predictions.jsonl, v25/literature_run.json |
| Motivation cases and the old test pool | historical/teaser_cases.json, historical/eligibility_flags.json |
| Encoder fits, subgroups, ranking, family folds, uncertainty and timing | v25/screened/README.md and the accompanying JSON and JSONL files |
| Historical localization, transfer across families and resampling | historical/diagnostics.json |
| Historical timings, modules, comparison methods and judges | historical/cost.json, historical/ssde_ablation_report.json, historical/literature_baseline_report.json, historical/llm_judge_model_comparison.json |
| Independent attribution | external/whowhen_exact.json, external/whowhen_graphmeta_report.json, external/whowhen_attribution_head_report.json |
| Two-task pilot | v26/receipts_redacted.json, pilot_cost.json, v26/predictions.jsonl, comparison.json |

## Boundaries

The old collection had 3,400 pairs, including deterministic AutoGen fixtures and a small ChatDev branch. Out of 1,263 non-augmented MetaGPT comparisons, sequential screening excluded 126 with shared event blocks, 17 missing accounting evidence and ten missing design evidence. After removing 160 self-comparisons, 950 pairs remain. Nine references have no eligible variant. Historical diagnostics used their own 446-pair test split and cannot be combined with the primary scores.

Distinct task IDs do not guarantee isolated logs. The retained states contain 131 pre-start events in 73 traces, less than one second before their process start. Matching the timestamp and message reveals 19 archive records across partitions, including nine between training and test. The audit flags all pairs derived from either side, including 43 test pairs. These are potential exposures, not a count of mislabeled rows. No claim of leakage-free text is warranted.

The two-task pilot is supplemental. Its six runs returned 13 distinct receipts, 35,070 tokens and USD 0.021007 in reported charges. All four observed pairs per version finished normally, leaving observed failure recall undefined. The matched plan contains eight other tasks with no new executions. Hypothetical prices in the cost file are arithmetic estimates only.

The package includes the frozen Table 4 weights and derived graph tensors. Raw MetaGPT logs, full source prompts and private workspaces remain excluded. The audit tables permit inspection of the selection criteria but cannot independently authenticate the underlying historical requests.

## Browser handoffs with live visual review

The browser study is separate from the 2,762 primary MetaGPT pairs and the historical AutoGen fixtures. It uses two logical AutoGen roles, 15 Grommet tasks, 75 screenshots and 60 controlled pairs. The full detector found five of six display faults among 12 held-out pairs. Removing its direct image features found six, with two false alarms for either fit. Both models could read the visual review. Ten of the 30 controlled faults across all splits persisted after a correct warning. See data/visual_v1/README.md in the dataset and experiments/visual/README.md in the code.

~~~sh
python experiments/visual/verify.py ../graphmeta-bench
~~~

The browser check requires Pillow. No paid calls or checkpoints are required to verify the stored outcomes.

## Local visual comparison and timing

Panels B and C of Table 7 share the same AutoGen cohort. Section 6.6 and Figure 6 examine the clipped heading and chart. Before review, the 30 pairs of matched displays have exactly equal nonvisual inputs. Only the visual inputs distinguish the two labels. The optional local head reaches 11/12 on the fixed test across five seeds and 57/60 under grouped rotation. Local image features alone match the aggregate result. This controlled comparison is specific to visibility loss. The original trained detector and the original visual study remain separate. See experiments/visual_local/README.md and data/visual_local/out/README.md.

~~~sh
python experiments/visual_local/verify_local.py ../graphmeta-bench
~~~
