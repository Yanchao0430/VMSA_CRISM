from __future__ import annotations

import argparse
from pathlib import Path


def existing_path_or_placeholder(value: str) -> str:
    return str(Path(value))

def main() -> None:
    parser = argparse.ArgumentParser(description="Run VMSA prediction on prepared CRISM inputs.")
    parser.add_argument("--config", default="configs/crism_vmsa_example.yaml", help="Path to a YAML config.")
    parser.add_argument("--checkpoint", required=False, help="Path to a model checkpoint.")
    parser.add_argument("--input", required=False, help="Prepared input array or manifest.")
    parser.add_argument("--output", default="outputs/predictions", help="Prediction output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments without loading data.")
    args = parser.parse_args()
    if args.dry_run:
        print(f"config={existing_path_or_placeholder(args.config)}")
        print(f"checkpoint={args.checkpoint or '<not provided>'}")
        print(f"input={args.input or '<not provided>'}")
        print(f"output={existing_path_or_placeholder(args.output)}")
        print("Dry run complete. No prediction was started.")
        return
    raise SystemExit("Prediction requires prepared inputs and a checkpoint; see docs/data_preparation.md.")


if __name__ == "__main__":
    main()
