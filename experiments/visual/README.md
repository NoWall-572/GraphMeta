# Browser experiment

The script in this directory is the live browser protocol. The older run_autogen_traces.py utility renders a fixture and is excluded. Table 7 (panel B) and Figure 6 in Section 6.6 use the separate data/visual_v1 archive. Keep the primary MetaGPT data unchanged.

## Verify without API calls

Use Python with Pillow and a sibling directory named graphmeta-bench containing the extracted data. No payment or model weights are required.

~~~sh
python experiments/visual/verify.py ../graphmeta-bench
~~~

The checker recomputes pixel differences, split membership, reported counts, thresholds, predictions, costs and stored hashes. The detector is scored after visual review and before the developer's final decision.

## Offline fit

Use a clean copy of the code. Place the extracted data/visual_v1 directory under its root. Run from the code root with src, scripts and experiments/visual on PYTHONPATH. Use the project's torch and torch-geometric environment. The recorded environment used Python 3.11.15, torch 2.11.0 CPU, torch-geometric 2.7.0, transformers 5.8.0, scikit-learn 1.3.2, NumPy 1.24.3 and Pillow 12.2.0. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 and PYTHONHASHSEED to 0. Only open trusted graph files. The following command writes results and five local checkpoints in the working copy.

~~~sh
python experiments/visual/train.py
~~~

The old MetaGPT preparation script opts into legacy_state_hash for exact reproduction. For new graphs the default is a pixel mask. Use scripts/train_eval.py's batch tuple to carry the schema flag to the SSDE gate.

## Optional live collection with costs

Only start in a separate working copy with a fresh data/visual_v1 directory. Copy plan.json from the dataset, then copy app.jsx, package.json and package-lock.json from this directory into data/visual_v1. The private original task manifests are only needed if rebuilding the selection with select_ui.py. Install Playwright 1.59.0 with Chromium, Pillow and NumPy. In an isolated agent environment install autogen-agentchat==0.7.5, autogen-ext[openai]==0.7.5 and openai==1.109.1. Use the offline torch environment for test_pixels.py and graphs.py, with locally cached openai/clip-vit-base-patch32 and microsoft/unixcoder-base models. Use the metered INFRON_API_KEY environment variable only for agents.py. Never publish the key or log headers. Calls submit issue titles, bounded agent replies and browser frames to the configured provider. Model outputs, availability and costs may vary.

~~~sh
cd data/visual_v1
npm ci --ignore-scripts
npx --no-install esbuild app.jsx --bundle --minify --outfile=app.js
cd ../..
python experiments/visual/test_pixels.py
python experiments/visual/screens.py
python experiments/visual/agents.py pilot
python experiments/visual/graphs.py pilot
python experiments/visual/agents.py batch
python experiments/visual/graphs.py all
python experiments/visual/train.py
~~~

The pilot gate checks data quality and a cost estimate. The implementation reserves a margin against a USD 1 budget and stops on invalid receipts. This is a client-side guard, not a provider spending limit. The independent archive verifier expects the frozen release and ledger. New runs require their own cost and quality review. The raw frames show React component states, not repository repairs.
