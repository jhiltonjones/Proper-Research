"""Phase 7 deliverable: complete provenance hashes for the full-geometry
study's datasets, lumen files, splits, and checkpoints -- so any later
reader can confirm which exact bytes a reported number came from,
without re-running the (expensive) generation/training pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result: dict = {"pooled_dataset": {}, "lumen_files": {}, "checkpoints": {}, "other": {}}

    pooled = args.campaign_dir / "pooled.npz"
    if pooled.exists():
        result["pooled_dataset"][str(pooled)] = sha256_of(pooled)

    manifest = args.campaign_dir / "campaign_manifest.json"
    if manifest.exists():
        result["other"][str(manifest)] = sha256_of(manifest)

    lumen_dir = args.campaign_dir / "lumen_files"
    if lumen_dir.exists():
        for f in sorted(lumen_dir.glob("*.json")):
            result["lumen_files"][str(f)] = sha256_of(f)

    split_path = args.training_dir / "split_assignment.json"
    if split_path.exists():
        result["other"][str(split_path)] = sha256_of(split_path)

    comparison = args.training_dir / "comparison_results.json"
    if comparison.exists():
        result["other"][str(comparison)] = sha256_of(comparison)

    for f in sorted(args.training_dir.glob("*.pt")):
        result["checkpoints"][str(f)] = sha256_of(f)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"[record_provenance_hashes] wrote {args.output} "
          f"({len(result['lumen_files'])} lumen files, {len(result['checkpoints'])} checkpoints)")


if __name__ == "__main__":
    main()
