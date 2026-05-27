from __future__ import annotations

import argparse
from pathlib import Path


def existing_path_or_placeholder(value: str) -> str:
    return str(Path(value))

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained VMSA checkpoint on a prepared CRISM split.")
    parser.add_argument("--config", default="configs/crism_vmsa_example.yaml", help="Path to a YAML config.")
    parser.add_argument("--checkpoint", required=False, help="Path to a model checkpoint.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to evaluate.")
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments without loading data.")
    args = parser.parse_args()
    if args.dry_run:
        print(f"config={existing_path_or_placeholder(args.config)}")
        print(f"checkpoint={args.checkpoint or '<not provided>'}")
        print(f"split={args.split}")
        print("Dry run complete. No evaluation was started.")
        return
    raise SystemExit("Evaluation requires a prepared dataset and checkpoint; see docs/data_preparation.md.")


if __name__ == "__main__":
    main()
