"""CPU adaptations for the frozen 383-pair primary comparison. See v25/recent_baselines.md.

Use only trusted GraphMeta tensors. Task IDs, MR names, file paths and archived
scores are excluded from the feature vectors. No provider calls are made.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np
import sklearn
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch_geometric.utils import negative_sampling

from evaluate_literature_baselines import _compute_metrics
from graphmeta.graph.features import NODE_FEATURE_NAMES as NAMES
from graphmeta.io.graph_dataset import load_graph_pairs

SPLITS = ("train", "val", "test")
SEED = 42
BATCH = 64
EPOCHS = {"midlog": 18, "gladpro": 30}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read_inputs(v):
    # The published manifest and the prior classifier's rows must refer to identical inputs.
    frozen = load(v / "splits.json")["splits"]
    assignment = {}
    for split, n in zip(SPLITS, (107, 23, 21)):
        tasks = frozen[split]["task_ids"]
        assert len(tasks) == len(set(tasks)) == n
        assert not set(tasks) & assignment.keys()
        assignment.update(dict.fromkeys(tasks, split))
    manifest = [json.loads(s) for s in (v / "graphs/graph_manifest.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    prior = [json.loads(s) for s in (v / "predictions.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    saved = {r["path"]: r for r in prior}
    assert len(manifest) == len(saved) == len(prior) == 2762
    assert len({r["path"] for r in manifest}) == len(manifest)
    for r in manifest:
        assert all(r[k] == saved[r["path"]][k] for k in
                   ("split", "task_id", "label", "mr_type", "synthetic_anomaly", "synthetic_benign"))
    records = sorted(load_graph_pairs(v / "graphs"), key=lambda r: r.path)
    assert len({r.path for r in records}) == len(records) == len(saved)
    splits = {k: [] for k in SPLITS}
    for r in records:
        s = saved[r.path]
        assert assignment[r.task_id] == s["split"] and s["label"] == r.label
        assert all(getattr(r, k) == s[k] for k in ("task_id", "mr_type", "synthetic_benign", "synthetic_anomaly"))
        for graph in (r.src, r.fol):
            assert graph.x.size(1) == len(NAMES) == 245 and torch.isfinite(graph.x).all()
        splits[s["split"]].append(r)
    assert [len(splits[k]) for k in SPLITS] == [1959, 420, 383]
    return splits


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def cut(scores, labels):
    """Same threshold grid and BA + 1e-4 F1 objective as the lightweight baselines."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    u = np.unique(x)
    c = np.unique(np.r_[u[0] - 1e-9, u, (u[:-1] + u[1:]) / 2, u[-1] + 1e-9])
    pos = np.sort(x[y == 1])
    neg = np.sort(x[y == 0])
    tp = len(pos) - np.searchsorted(pos, c)
    tn = np.searchsorted(neg, c)
    objective = (tp / len(pos) + tn / len(neg)) / 2 + 1e-4 * (2 * tp / (tp + len(pos) + len(neg) - tn))
    i = int(objective.argmax())
    return float(c[i]), float(objective[i])


def events(graph):
    # Stable sort preserves log order for events with equal timestamps.
    return graph.x[torch.argsort(graph.node_time, stable=True)].float()


# Cho et al., NeurIPS 2026, Sec. 4.3. Use a last-activity automaton on the training fold.
# The stored trace schema has no raw tool strings. Use the node type and the actor bits.
def activity(x):
    return (int(np.argmax(x[:3])), tuple(np.flatnonzero(x[14:21] > 0.5).tolist()))


def fit_fsm(train):
    counts = defaultdict(Counter)
    vocabulary = set()
    traces = {}
    for r in train:
        traces.setdefault(r.source_trace_id, r.src)
        traces.setdefault(r.followup_trace_id, r.fol)
    for graph in traces.values():
        prev = "start"
        for node in events(graph).numpy():
            state = activity(node)
            counts[prev][state] += 1
            vocabulary.add(state)
            prev = state
        counts[prev]["end"] += 1
    states = sorted(vocabulary) + ["other"]
    errors = [NAMES.index("marker_" + k) for k in ("error", "exception", "traceback", "timeout", "failed_test")]

    def describe(graph):
        arr = events(graph).numpy()
        ids = [activity(x) for x in arr]
        ids = [i if i in vocabulary else "other" for i in ids]
        n = len(ids)
        features = []
        for state in states:
            mask = np.array([i == state for i in ids])
            if not mask.any():
                features.extend([0.] * 7)
                continue
            values = arr[mask]
            times = values[:, NAMES.index("time_norm")]
            length = values[:, NAMES.index("char_log")]
            features.extend([mask.mean(), length.mean(), length.max(), values[:, errors].max(1).mean(),
                             times.mean(), times.std(), mask[:max(1, n // 2)].mean()])
        probs = []
        for u, v in zip(["start"] + ids, ids + ["end"]):
            row = counts.get(u, {})
            probs.append((row.get(v, 0) + 1.) / (sum(row.values()) + len(states) + 1))
        bits = -np.log2(probs)
        k = len(bits) // 2
        features.extend([bits.mean(), bits.max(), bits[k:].mean() - bits[:k].mean(),
                         min(probs), (bits > 3.).mean()])
        return np.asarray(features)

    def matrix(pairs):
        features = []
        for r in pairs:
            a, b = describe(r.src), describe(r.fol)
            features.append(np.r_[a, b, b - a, abs(b - a)])
        return np.stack(features)

    y = np.array([r.label for r in train])
    X = matrix(train)
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)
    select = LogisticRegression(penalty="l1", solver="liblinear", max_iter=3000,
                                class_weight="balanced", random_state=SEED).fit(X, y)
    keep = np.abs(select.coef_[0]) > 1e-8
    assert keep.any()
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED)
    clf.fit(X[:, keep], y, sample_weight=compute_sample_weight("balanced", y))
    log = {"train_traces": len(traces), "states": len(vocabulary), "paired_dim": X.shape[1],
           "selected": int(keep.sum()), "trees": 200, "depth": 3}
    return lambda rows: clf.decision_function(scaler.transform(matrix(rows))[:, keep]).tolist(), log


# Yang et al., KDD 2025. Two GIN layers, stochastic subgraph gate and learned prototypes.
def paired_graph(r):
    n = r.src.x.size(0)
    nodes = torch.cat([F.pad(r.src.x, (0, 1), value=-1.), F.pad(r.fol.x, (0, 1), value=1.)])
    edges = torch.cat((r.src.edge_index, r.fol.edge_index + n), 1)
    return nodes, edges


def collate(graphs):
    offset = 0
    batch, edges = [], []
    for k, (nodes, edge) in enumerate(graphs):
        edges.append(edge + offset)
        batch.append(torch.full((len(nodes),), k, dtype=torch.long))
        offset += len(nodes)
    return torch.cat([x for x, _ in graphs]), torch.cat(edges, 1), torch.cat(batch), len(batch)


class PrototypeGIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(246, 128), nn.ReLU(), nn.Linear(128, 128)),
            nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 64))])
        self.prototypes = nn.Parameter(nn.init.orthogonal_(torch.empty(2, 64)))
        self.gate = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, x, edge, batch, n, weights=None):
        src, dst = edge
        for layer in self.layers:
            messages = x[src] if weights is None else x[src] * weights
            x = F.dropout(F.relu(layer(x + torch.zeros_like(x).index_add_(0, dst, messages))),
                          p=.3, training=self.training)
        pooled = x.new_zeros(n, 64).scatter_reduce_(0, batch[:, None].expand_as(x), x, "amax", include_self=False)
        return pooled, x

    def similarity(self, pooled):
        return F.normalize(pooled) @ F.normalize(self.prototypes).T

    def forward(self, pack, assignment=None):
        x, edge, batch, n = pack
        all_z, features = self.encode(*pack)
        if assignment is None:
            assignment = self.similarity(all_z).argmax(1)
        logits = self.gate(torch.cat([features, self.prototypes[assignment[batch]]], 1))
        if self.training:
            logits = logits + torch.logit(torch.rand_like(logits), eps=1e-7)
        node = logits.sigmoid()
        gate = node[edge[0]] * node[edge[1]]
        pooled, _ = self.encode(x * node, edge, batch, n, gate)
        sim = self.similarity(pooled)
        if not self.training:
            return -sim.max(1).values
        weights = sim.softmax(1)
        mask = F.one_hot(assignment, 2).bool()
        log_ratio = (weights[~mask] - weights[mask]).mean() / .2

        def kl(p, target):
            p = p.clamp(1e-7, 1 - 1e-7)
            return (p * (p / target).log() + (1 - p) * ((1 - p) / (1 - target)).log()).mean()

        def reconstruction(e, sign):
            probability = (features[e[0]] * features[e[1]]).sum(1).sigmoid()
            return -torch.log((probability if sign else 1 - probability) + 1e-15).mean()

        recon = reconstruction(edge, True) + reconstruction(negative_sampling(edge, len(x)), False)
        balance = (weights.mean(0).norm() * math.sqrt(2) - 1) / (math.sqrt(2) - 1)
        loss = recon + .5 * log_ratio + .5 * (kl(node, .7) + kl(gate, .49)) + 50 * balance
        return loss, sim.detach().argmax(1)


def batched(values, n):
    return [values[i:i + n] for i in range(0, len(values), n)]


def fit_graph(train):
    normal = [paired_graph(r) for r in train if r.label == 0]
    assert len(normal) == 987
    net = PrototypeGIN()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    net.eval()
    with torch.no_grad():
        membership = torch.cat([net.similarity(net.encode(*collate(b))[0]).argmax(1)
                                for b in batched(normal, 128)])

    def step(epoch):
        net.train()
        losses = []
        for ids in torch.randperm(len(normal)).split(128):
            opt.zero_grad(set_to_none=True)
            loss, new = net(collate([normal[i] for i in ids.tolist()]), membership[ids])
            membership[ids] = new
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def score(rows):
        return torch.cat([net(collate([paired_graph(r) for r in group]))
                          for group in batched(rows, 128)]).tolist()

    return net, step, score


# He et al., ICSE 2025. One paired run forms a bag. Each aligned position
# supplies a local instance. The short traces require shorter patches.
def sequence(r):
    a, b = events(r.src), events(r.fol)
    n = max(len(a), len(b))
    left = F.pad(F.pad(a, (0, 1), value=1.), (0, 0, 0, n - len(a)))
    right = F.pad(F.pad(b, (0, 1), value=1.), (0, 0, 0, n - len(b)))
    return torch.cat([left, right, (right - left).abs()], dim=1)


def pack_logs(items):
    lengths = torch.tensor([len(i) for i in items])
    data = nn.utils.rnn.pad_sequence(items, batch_first=True)
    return data, torch.arange(data.shape[1])[None, :] < lengths[:, None]


class BagRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(738, 48)
        self.patch = nn.LSTM(48, 32, 2, bidirectional=True, batch_first=True, dropout=.5)
        self.attention = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.mixer = nn.ModuleList(nn.Conv1d(64, 48, k) for k in (3, 4, 5))
        self.head = nn.Sequential(nn.Linear(144, 32), nn.ReLU(), nn.Dropout(.6), nn.Linear(32, 1))

    def forward(self, seq, mask):
        b, n, _ = seq.shape
        z = self.embed(seq) * mask.unsqueeze(-1)
        patches = F.pad(z, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(2, 3).reshape(-1, 3, 48)
        states, _ = self.patch(patches)
        h = (states * self.attention(states).softmax(1)).sum(1).reshape(b, n, 64)
        h = (h * mask.unsqueeze(-1)).transpose(1, 2)
        # Each event sees five neighbouring patches. Convolutions share weights across windows.
        mixed = [F.max_pool1d(F.relu(conv(F.pad(h, (2, 2)))), 6 - k, stride=1)
                 for k, conv in zip((3, 4, 5), self.mixer)]
        feat = torch.cat(mixed, 1).transpose(1, 2)
        return self.head(feat).squeeze(-1), feat


def fit_mil(train):
    net = BagRanker()
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    groups = [[sequence(r) for r in train if r.label == y] for y in (0, 1)]
    data, valid = pack_logs(groups[0] + groups[1])
    net.eval()
    with torch.no_grad():
        init = [net(data[ix], valid[ix])[1][valid[ix]]
                for ix in torch.arange(len(groups[0])).split(BATCH)]
        center = torch.cat(init).mean(0)

    def step(epoch):
        net.train()
        # Match each negative bag to a positive bag, cycling the shorter class.
        a = torch.randperm(len(groups[0]))
        b = torch.randperm(len(groups[1])) + len(a)
        b = torch.cat([b, b[:len(a) - len(b)]])
        loss_tot = []
        for i, j in zip(a.split(BATCH // 2), b.split(BATCH // 2)):
            ix = torch.cat((i, j))
            mn, mp = valid[i], valid[j]
            opt.zero_grad(set_to_none=True)
            raw, feat = net(data[ix], valid[ix])
            neg, pos = raw.chunk(2)
            worst = neg.sigmoid().masked_fill(~mn, -1.).max(1).values
            score = pos.sigmoid()
            with torch.no_grad():
                if epoch <= 2:
                    chosen = score.masked_fill(~mp, -1.).argmax(1)
                else:
                    # Scalar k-means, deterministic extrema and midpoint initialization.
                    lo = score.masked_fill(~mp, 2.).amin(1)
                    hi = score.masked_fill(~mp, -1.).amax(1)
                    means = torch.stack([lo, (lo + hi) / 2, hi], 1)
                    for _ in range(15):
                        group = (score[:, :, None] - means[:, None, :]).abs().argmin(-1)
                        member = F.one_hot(group, 3).bool() & mp[:, :, None]
                        count = member.sum(1)
                        avg = (member * score[:, :, None]).sum(1) / count.clamp_min(1)
                        means = torch.where(count > 0, avg, means)
                    top = means.masked_fill(count == 0, -1.).argmax(1)
                    candidates = (group == top[:, None]) & mp
                    # Highest scoring tenth of the high cluster, at least one.
                    rank = score.masked_fill(~candidates, -1.).argsort(1, descending=True).argsort(1)
                    pick = (rank <= (candidates.sum(1) // 10)[:, None]) & candidates
                if epoch <= 2:
                    pick = F.one_hot(chosen, score.shape[1]).bool()
            from_center = (feat - center).square().sum(2)
            normal, abnormal = from_center.chunk(2)
            compact = normal[mn].mean()
            gap = F.relu(2 - abnormal + compact) if epoch > 2 else torch.zeros_like(abnormal)
            rank_loss = F.relu(1 - score + worst[:, None]) + .1 * gap
            loss = ((rank_loss * pick).sum(1) / pick.sum(1)).mean() + neg[mn].square().mean() + .1 * compact
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            loss_tot.append(loss.item())
        return float(np.mean(loss_tot))

    def score(rows):
        result = []
        for part in batched(rows, BATCH):
            seq, mask = pack_logs([sequence(r) for r in part])
            raw, _ = net(seq, mask)
            result.extend(raw.masked_fill(~mask, -torch.inf).amax(1).tolist())
        return result

    return net, step, score


def train_nn(name, train, val):
    net, step, score = (fit_graph if name == "gladpro" else fit_mil)(train)
    history, best = [], -math.inf
    for epoch in range(1, EPOCHS[name] + 1):
        loss = step(epoch)
        net.eval()
        with torch.no_grad():
            val_scores = score(val)
        assert math.isfinite(loss) and np.isfinite(val_scores).all()
        threshold, objective = cut(val_scores, [r.label for r in val])
        history.append(dict(epoch=epoch, loss=loss, objective=objective, threshold=threshold))
        if objective > best:
            best, chosen, weights = objective, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(name, epoch, "val objective", round(objective, 6), flush=True)
    net.load_state_dict(weights)
    net.eval()

    @torch.no_grad()
    def predict(rows):
        return score(rows)

    return predict, {"best_epoch": chosen, "history": history}


def run(v, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    stamp = time.perf_counter()
    rows = read_inputs(v)
    print("Data ready", round(time.perf_counter() - stamp, 2), flush=True)
    report = {"seed": SEED, "split_sha256": sha(v / "splits.json"),
              "manifest_sha256": sha(v / "graphs/graph_manifest.jsonl"),
              "script_sha256": sha(Path(__file__)),
              "versions": {"torch": str(torch.__version__), "numpy": np.__version__,
                           "sklearn": sklearn.__version__, "python": sys.version.split()[0]},
              "methods": {}}
    decisions = []
    for name in ("agent_fsm", "gladpro", "midlog"):
        seed()
        start = time.perf_counter()
        if name == "agent_fsm":
            model, log = fit_fsm(rows["train"])
        else:
            model, log = train_nn(name, rows["train"], rows["val"])
        scores = {s: model(rows[s]) for s in ("val", "test")}
        t, _ = cut(scores["val"], [r.label for r in rows["val"]])
        if "best_epoch" in log:
            assert math.isclose(t, log["history"][log["best_epoch"] - 1]["threshold"], abs_tol=1e-6)
        log["threshold"] = t
        log["training_pairs"] = 987 if name == "gladpro" else 1959
        log["seconds"] = round(time.perf_counter() - start, 3)
        for split in ("val", "test"):
            cases = rows[split]
            assert len(cases) == len(scores[split]) and np.isfinite(scores[split]).all()
            log[split] = _compute_metrics(scores[split], [r.label for r in cases], t)
            for r, value in zip(cases, scores[split]):
                decisions.append(dict(method=name, split=split, path=r.path, task_id=r.task_id,
                                      label=r.label, score=value, prediction=int(value >= t)))
        report["methods"][name] = log
        print(name, log["seconds"], log["test"], flush=True)
        (out / "recent_predictions.jsonl").write_text("".join(json.dumps(d, allow_nan=False) + "\n"
                                                             for d in decisions), encoding="utf8", newline="\n")
        (out / "recent_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v25", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.v25, args.output)
