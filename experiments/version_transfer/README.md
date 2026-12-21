# Offline scope

The dataset already contains the primary graph pairs. Use scripts/verify_release.py with the dataset root as its argument. The verifier does not train, score a model, download weights, or call a service.

The historical builder prepare.py requires private task manifests, the raw archive, the original graph manifest and a local text encoder. audit.py checks the original inputs and saved labels. The private input paths and raw workspaces are absent. Do not run the builder against the packaged snapshot. tensors.py documents the local consistency check and requires trusted PyTorch files.

The recorded run used scripts/train_eval.py and experiments/version_transfer/offline.yaml, binary cross-entropy, eight epochs and the supplied split. The script scripts/evaluate_baselines.py contains the lightweight comparisons. The newer runner code handles run boundaries and explicit image transport. It does not retroactively change any saved prediction.
