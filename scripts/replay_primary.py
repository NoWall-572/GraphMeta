"""Replay the frozen Table 4 SSDE on CPU from the released dataset. No training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from verify_release import check, main as verify_files, load, lines, CHECKPOINT


def replay(root):
    verify_files(root)
    base = root / 'data/version_transfer'
    v = base / 'v25'
    # Check the graph inventory against this code revision before PyG deserialization.
    items = sorted(line for line in (base / 'SHA256SUMS').read_text().splitlines()
                   if '  v25/graphs/' in line)
    fingerprint = hashlib.sha256('\n'.join(items).encode()).hexdigest()
    check(len(items) == 2763 and fingerprint == 'c34928aa2a1f6809f7f3a10b67c378eb51ccda4b71e92a7ea93a7a8b056bb475',
          'Unexpected graph bundle')
    for name, expected in [('splits.json','8713eab5f6f0abba7131d5a47afc6a663586fc2bdeb69cef7e4fc58a54cade57'),
                           ('predictions.jsonl','6bda71d8626342ef7a9768218d48feb968f28eae3186b52d430ae067ce2ba773')]:
        check(hashlib.sha256((v/name).read_bytes()).hexdigest() == expected, name)

    import torch
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
    from train_eval import SSDE, _batch_tuple, _collate, load_graph_pairs
    torch.set_num_threads(1)
    checkpoint = torch.load(v/'ssde.pt', map_location='cpu', weights_only=True)
    cfg = dict(checkpoint['config'])
    check(cfg.pop('feature_mask') == 'none', 'Incompatible feature mask')
    threshold = checkpoint['threshold']
    check(threshold == load(v/'results.json')['best_threshold'] == 0.12104041501879692, 'Threshold')
    model = SSDE(**cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    truth = {r['path']: r for r in lines(v/'predictions.jsonl')}
    records = load_graph_pairs(v/'graphs')
    check(len(records) == len(truth) == len({r.path for r in records}) == 2762, 'Pair count')
    labels, probs = [], []
    mismatches, error = 0, 0.0
    with torch.inference_mode():
        for start in range(0, len(records), 4):
            group = records[start:start+4]
            src, fol, _ = _collate([(r.src, r.fol, r.label) for r in group])
            scores = model(_batch_tuple(src), _batch_tuple(fol)).score.sigmoid().flatten().tolist()
            check(len(scores) == len(group), 'Incomplete batch')
            for record, score in zip(group, scores):
                target = truth[record.path]
                check(math.isfinite(score) and target['label'] == record.label
                      and target['task_id'] == record.task_id and target['threshold'] == threshold, record.path)
                mismatches += int((score >= threshold) != target['prediction'])
                error = max(error, abs(score - target['probability']))
                if target['split'] == 'test':
                    labels.append(record.label)
                    probs.append(score)
    check(len(labels) == 383 and sum(labels) == 192, 'Test support')
    hard = [int(p >= threshold) for p in probs]
    metrics = dict(balanced_accuracy=balanced_accuracy_score(labels, hard), f1=f1_score(labels, hard),
                   roc_auc=roc_auc_score(labels, probs), average_precision=average_precision_score(labels, probs))
    print(f'CPU replay: {len(records)} pairs, {mismatches} changed decisions, max probability difference {error:.3g}')
    print('Test:', ' '.join(f'{k}={value:.4f}' for k, value in metrics.items()))
    check(mismatches == 0 and error <= 1e-5, 'Replay differs from archived predictions')
    reference = load(v/'results.json')['test']
    check(all(round(value, 4) == round(reference[k], 4) for k, value in metrics.items()), 'Table 4')
    return dict(checkpoint_sha256=CHECKPOINT, pairs=len(records), test=len(labels), threshold=threshold,
                changed=mismatches, max_probability_delta=error, metrics=metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Dataset directory containing data/')
    parser.add_argument('--report', type=Path, help='Optional new JSON file')
    opts = parser.parse_args()
    for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'
    report = replay(opts.root.resolve())
    if opts.report:
        with opts.report.open('x', encoding='utf-8') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
