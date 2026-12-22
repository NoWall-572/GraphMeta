# Offline scope

The dataset already contains the primary graph pairs. Use scripts/verify_release.py with the dataset root as its argument. The verifier does not train, score a model, download weights, or call a service.

The historical builder prepare.py requires private task manifests, the raw archive, the original graph manifest and a local text encoder. audit.py checks the original inputs and saved labels. The private input paths and raw workspaces are absent. Do not run the builder against the packaged snapshot. tensors.py documents the local consistency check and requires trusted PyTorch files.

The recorded run used scripts/train_eval.py and experiments/version_transfer/offline.yaml, binary cross-entropy, eight epochs and the supplied split. The script scripts/evaluate_baselines.py contains the lightweight comparisons. The newer runner code handles run boundaries and explicit image transport. It does not retroactively change any saved prediction.

## Reproduce LogSD-style and MotifCAR-style

Run the offline checks in the main README first. The second verifier reconstructs the validation thresholds and metrics from 10,142 decisions using the Python standard library. The primary test set contains 383 pairs. The control removes benign edits in all splits, leaving 320 test pairs.

To refit the two classifiers, use a trusted copy of the graph tensors and the environment in v25/literature_run.json. From the code root with the extracted dataset in a sibling graphmeta-bench directory, run the following command. It writes to a separate output directory.

~~~bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/evaluate_literature_baselines.py --graphs-dir ../graphmeta-bench/data/version_transfer/v25/graphs --split-file ../graphmeta-bench/data/version_transfer/v25/splits.json --output-json rerun/literature_baseline_report.json --output-md rerun/literature_baseline_report.md --output-predictions-jsonl rerun/literature_predictions.jsonl
~~~

The experiment uses CPU graph features. No model endpoint or SSDE checkpoint is required. The evaluator defaults to the historical paths when run without arguments. Both input paths above are necessary for the primary comparison.

## Reproduce Agent FSM, MIDLog and GLADPro

Use the same 383 primary test pairs. The standard-library verifier checks the 2,409 validation and test decisions in v25/recent_predictions.jsonl against the saved labels and split. The optional CPU refit uses trusted graph tensors and never loads the SSDE checkpoint. The stored protocol, reference versions, papers and implementation differences are in v25/recent_baselines.md.

~~~sh
python scripts/verify_recent.py ../graphmeta-bench
python scripts/evaluate_recent_baselines.py --v25 ../graphmeta-bench/data/version_transfer/v25 --output rerun/recent
python scripts/verify_recent.py ../graphmeta-bench --results rerun/recent
~~~

## Verify the screened diagnostics

Run the following command from the code root with the extracted dataset in a sibling directory. The data file v25/screened/README.md documents the ten refits and the separate frozen checkpoint. It includes commands for fitting, subgroup checks, held-out families, event rankings, resampling and timing.

~~~sh
python scripts/verify_screened.py ../graphmeta-bench
~~~

The standard-library check uses the supplied predictions and ranks. The dataset also includes v25/ssde.pt for CPU replay.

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
