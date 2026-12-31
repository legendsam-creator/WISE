from __future__ import annotations

import argparse
from pathlib import Path

from .grounder import TinyLexicalGrounder, write_training_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WISE-N's tiny primitive grounder")
    parser.add_argument("--output", default="artifacts/wise_primitive_grounder.npz")
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    model = TinyLexicalGrounder.train(epochs=args.epochs)
    model.save(args.output)
    write_training_manifest(Path(args.output).with_name("training_manifest.json"))
    print({"output": args.output, "parameters": model.parameter_count,
           "raw_bytes": model.raw_bytes, "labels": len(model.bias)})


if __name__ == "__main__":
    main()
