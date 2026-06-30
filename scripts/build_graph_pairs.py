"""Build graph pairs from JSONL traces."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

for module_name in ("torch", "torch_geometric"):
    if importlib.util.find_spec(module_name) is None:
        raise SystemExit(
            f"Missing dependency '{module_name}'. "
            "Run graph building with the GraphMeta environment, for example: "
            ".\\.venv\\Scripts\\python.exe scripts\\build_graph_pairs.py --config configs\\default.yaml"
        )

from graphmeta import load_config
from graphmeta.encoders import MultimodalNodeEncoder, NodeEncoderConfig
from graphmeta.io.trace_pairs import build_graph_pairs_from_traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--traces-dir", type=str, default=None)
    parser.add_argument("--graphs-dir", type=str, default=None)
    parser.add_argument(
        "--include-source-missing",
        action="store_true",
        help="Keep diagnostic pairs with placeholder source graphs when no normal source trace exists.",
    )
    parser.add_argument("--no-clean", action="store_true", help="Do not remove old generated .pt graph files before rebuilding.")
    args = parser.parse_args()

    config = load_config(args.config)
    traces_root = Path(args.traces_dir or config.data.traces_dir)
    graphs_root = Path(args.graphs_dir or config.data.graphs_dir)
    graphs_root.mkdir(parents=True, exist_ok=True)
    node_encoder = MultimodalNodeEncoder(
        NodeEncoderConfig(
            text_encoder=config.model.text_encoder,
            vision_encoder=config.model.vision_encoder,
            text_dim=config.model.text_embedding_dim,
            vision_dim=config.model.vision_embedding_dim,
            mode=config.model.encoder_mode,
            cache_dir=config.model.encoder_cache_dir,
            local_files_only=config.model.encoder_local_files_only,
            fallback=config.model.encoder_fallback,
        )
    )

    count = build_graph_pairs_from_traces(
        traces_root,
        graphs_root,
        include_source_missing=args.include_source_missing,
        clean_existing=not args.no_clean,
        node_encoder=node_encoder,
    )
    print(f"Wrote {count} graph pairs to {graphs_root}.")
    print(f"Encoder status: {node_encoder.status}")


if __name__ == "__main__":
    main()
