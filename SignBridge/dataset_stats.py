"""Print and save how many samples each person recorded for each sign (for the data card/report)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from signbridge import config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_PATH))
    ap.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    args = ap.parse_args(argv)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data, usecols=["person", "sign"])
    table = pd.crosstab(df["person"], df["sign"], margins=True, margins_name="total")
    print(table)
    (out / "dataset_summary.md").write_text(
        f"Rows: {len(df)}  People: {df['person'].nunique()}  Signs: {df['sign'].nunique()}\n\n" + table.to_markdown() + "\n")
    ax = pd.crosstab(df["sign"], df["person"]).plot(kind="bar", stacked=True, figsize=(8, 4))
    ax.set_ylabel("samples (rows)")
    ax.set_title("Dataset: samples per sign, coloured by person")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(out / "dataset_counts.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
