# Direct image evidence in browser handoffs

This follow-up uses the same 75 frames, 15 Grommet tasks and 60 controlled pairs as data/visual_v1. It never calls an agent. No clean control render, DOM, case ID, post-action image or intervention label is a feature. Table 7 reports the seed-42 comparison in panel B and the direct image comparison in panel C. Section 6.6 and Figure 6 examine the two clipped interfaces. The old cases motivated the method. The study is exploratory, and the five folds do not constitute an independent replication.

## Why the timing matters

Visual QA supplies a text description of the frame. After review, even a model without screenshot access can read it. Before review, the recorded task, developer reply, action and browser state text are identical for both members of every same-width contrast. The paired reference is common. All 30 contrasts pass a bitwise check of the model inputs after removing the two visual tensors, including all graph structure and time fields. Every deterministic classifier then gives one score to a positive and a negative. Any single threshold classifies exactly half correctly. Both BA and AUC are exactly 0.5. A different sensor such as DOM telemetry could break that equality.

## How to reproduce

Use the code root with src, scripts and experiments/visual_local on PYTHONPATH. The dataset folder visual_v1 must be inside data. Use a working copy for fitting. The code trusts only graph files whose hashes match the original study manifest. Verify the source of model files before loading them. Python 3.11, PyTorch 2.11.0 CPU, PyG 2.7.0, scikit-learn 1.3.2, NumPy 1.24.3, Pillow 12.2.0 and the project dependencies were used. Set PYTHONHASHSEED=0, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. For the raw input scoring test use locally cached UniXcoder and CLIP with transformers 5.8.0.

Only the Python standard library is needed to check stored results from a separate dataset root.

~~~sh
python experiments/visual_local/verify_local.py ../graphmeta-bench
~~~

For a full refit, copy data/visual_v1 into a fresh working tree and run from the code root. The first command rebuilds all edges and node feature blocks from trace content. Previously computed event-local UniXcoder and CLIP outputs are reused. The entire five-node graph for each view must match its archived counterpart exactly before the four-node prefix can be evaluated. The four-node graph is rebuilt without any reviewer event. The tests additionally encode raw screenshots and text with local models.

~~~sh
python experiments/visual_local/prepare_views.py
python experiments/visual_local/fit_views.py --workers 4
python experiments/visual_local/verify_local.py --write
python experiments/visual_local/test_views.py
python experiments/visual_local/score_frames.py data/visual_v1/study/6246/base data/visual_v1/study/6246/v1 --time before
~~~

The scoring command takes two directories with screen.png in each and a common parent Coder.json containing prompt and answer. Use --time after to include the answer in VisualQA.json in each directory. Neither labels nor task IDs are needed for inference. The checkpoint and validation cutoff come from the fixed-split seed-42 refit.

## Local visual extension

LocalSSDE extends SSDE only for the one-frame-per-graph pixel schema. When disabled, image inputs and masks are zeroed and no local descriptor is passed. The new head measures local losses directly on the two frames. It appends a linear contribution to the logit. Horizontal and vertical edge sums repeat at both scales. The two-scale joint mass and unmatched mass supply the spatial information. The repeated totals are shared measurements, not independent features. Training-only centering and scale estimates, weights, validation scores and chosen thresholds are recorded. No raw browser data enter the MetaGPT graphs. See protocol.md for the fixed design.

The protocol uses 60 SSDE fits (two times by three variants by ten seed/split combinations), six logistic controls and six validation-calibrated global distance controls. The lightweight models are image-only, so each is run once per partition. All predictions and both control models are included even if they outperform a graph variant. Fixed-split sample standard deviations reflect optimization variability, not uncertainty across tasks.

## Findings

| Method | Before, mean BA | After, mean BA | Before, five-fold BA | After, five-fold BA |
| --- | ---: | ---: | ---: | ---: |
| SSDE without direct pixels | 50.0% | 71.7% | 50.0% | 80.0% |
| SSDE with global CLIP | 53.3% | 73.3% | 53.3% | 81.7% |
| SSDE with CLIP and local detail | 91.7% | 91.7% | 95.0% | 95.0% |
| Global CLIP cosine distance | 75.0% | 75.0% | 65.0% | 65.0% |
| Local detail logistic regression | 91.7% | 91.7% | 95.0% | 95.0% |

The local extension correctly separates all 30 matched pairs by score in the rotating folds, but thresholding still misses two altered views and flags one intact view. On the fixed split it correctly classifies the two previously misclassified intact charts, yet misses Grommet 6246 v1 for every seed. The threshold was not adjusted. The image-only logistic control matches its aggregate accuracy. The study shows the need for a discriminating observation before review under the available inputs. It does not establish that this architecture is uniquely necessary, or that visual similarity detects arbitrary semantic defects.

See data/visual_local/out/design.json for split membership and nonvisual fingerprints, runs/ for all validation histories and test scores, predictions.csv for per-case decisions, and summary.json for counts, task-level correct decisions, within-width comparisons and metrics. The five folds reuse the 15 tasks with nine train, three validation and three test tasks for each fold. Report the five-fold analysis separately from the fixed test. Never sum the test counts over seeds as if the repeated cases were independent.
