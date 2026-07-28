"""Build and optionally cache the feature parquet file."""

from __future__ import annotations

import argparse
from pathlib import Path

from ml.cricsheet import build_feature_dataframe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("all_json"))
    parser.add_argument("--output", type=Path, default=Path("data/features.parquet"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = build_feature_dataframe(args.data_dir, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Saved {len(df):,} rows to {args.output}")


if __name__ == "__main__":
    main()
