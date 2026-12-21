# GraphMeta results for the ISSTA manuscript

**Can We Catch Agent Teams Going off Track Without an Oracle?**

The primary evaluation uses the screened MiMo V2.5 Pro MetaGPT cohort. A reference is the comparison anchor and may have been collected later. A model accounting marker supports use of the model path. Only the separate MiMo V2.6 Pro pilot has per-request gateway receipts.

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

## Evidence map

All paths below are relative to data/version_transfer in the dataset.

| Paper material | Files |
| --- | --- |
| Screening and label definitions | v25/eligibility.csv, audit/trace_audit.csv, audit/pair_audit.csv, audit/audit_summary.json |
| Pair assignments, relations and families | v25/graphs/graph_manifest.jsonl, v25/splits.json, v25/cohort.json |
| Main comparisons and errors | v25/results.json, v25/baselines.json, v25/predictions.jsonl, comparison.json |
| Graph dimensions and node counts | audit/tensor_audit.json |
| Motivation cases and the old test pool | historical/teaser_cases.json, historical/eligibility_flags.json |
| Historical localization, transfer across families and resampling | historical/diagnostics.json |
| Historical timings, modules, comparison methods and judges | historical/cost.json, historical/ssde_ablation_report.json, historical/literature_baseline_report.json, historical/llm_judge_model_comparison.json |
| Independent attribution | external/whowhen_graphmeta_report.json, external/whowhen_attribution_head_report.json |
| Two-task pilot | v26/receipts_redacted.json, pilot_cost.json, v26/predictions.jsonl, comparison.json |

## Boundaries

The old collection had 3,400 pairs, including deterministic AutoGen fixtures and a small ChatDev branch. Out of 1,263 non-augmented MetaGPT comparisons, sequential screening excluded 126 with shared event blocks, 17 missing accounting evidence and ten missing design evidence. After removing 160 self-comparisons, 950 pairs remain. Nine references have no eligible variant. Historical diagnostics used their own 446-pair test split and cannot be combined with the primary scores.

Distinct task IDs do not guarantee isolated logs. The retained states contain 131 pre-start events in 73 traces, less than one second before their process start. Matching the timestamp and message reveals 19 archive records across partitions, including nine between training and test. The audit flags all pairs derived from either side, including 43 test pairs. These are potential exposures, not a count of mislabeled rows. No claim of leakage-free text is warranted.

The two-task pilot is supplemental. Its six runs returned 13 distinct receipts, 35,070 tokens and USD 0.021007 in reported charges. All four observed pairs per version finished normally, leaving observed failure recall undefined. The matched plan contains eight other tasks with no new executions. Hypothetical prices in the cost file are arithmetic estimates only.

The public package supports independent verification of stored decisions. It omits the raw logs, prompts, private workspaces and checkpoint. The audit tables permit inspection of the selection criteria but cannot independently authenticate the underlying historical requests.

