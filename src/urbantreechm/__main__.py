"""Command line: ``python -m urbantreechm positions.csv result.csv`` adds probability, decision, height and contributions."""
import argparse

import pandas as pd

from .fusion import load_model, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", help="CSV with the columns m5, m9, c10, c30, p90, p50, p10, p50m, b10, b30")
    parser.add_argument("result", help="CSV to write")
    parser.add_argument("--model", help="coefficients other than those of the package")
    args = parser.parse_args()
    table = pd.read_csv(args.positions)
    pd.concat([table, predict(table, load_model(args.model))], axis=1).to_csv(args.result, index=False)


if __name__ == "__main__":
    main()
