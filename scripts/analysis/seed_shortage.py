"""How often does an event have fewer valid dynamic queries (seeds) than particles, and when in training?

In such an event Matcher without relative_padding_cost gives the queries wrong targets (see Matcher). This reads the
losses.csv files that tunediag.LossCSV already wrote, so it needs no GPU and no new run:

    python scripts/analysis/seed_shortage.py RUN1/losses.csv RUN2/losses.csv

Training rows are single steps, averaged over the GPUs (2 events with 2 GPUs). So "short" is a lower estimate: one short
event can hide behind a rich one. Validation rows are epoch means.
"""

import argparse
from pathlib import Path

import pandas as pd

QUERIES, PARTICLES = "final_track_valid_num_queries", "num_particles"


def shortage_table(path: Path, bins_per_epoch: int = 4, max_epoch: int = 5) -> pd.DataFrame:
    """One row per part of an epoch: median seeds and particles, and the share of logged steps with too few seeds.

    Raises:
        ValueError: If the file has no query and particle counts.
    """
    rows = pd.read_csv(path)
    rows = rows[rows["epoch"] < max_epoch]
    # A resumed run can log a step twice: keep the last
    train = rows[rows["key"].isin([f"train/{QUERIES}", f"train/{PARTICLES}"])]
    train = train.pivot_table(index=["epoch", "global_step"], columns="key", values="value", aggfunc="last").dropna().reset_index()
    if train.empty:
        raise ValueError(f"{path} has no train/{QUERIES} and train/{PARTICLES} rows")
    train["part"] = train.groupby("epoch")["global_step"].transform(lambda s: pd.cut(s, bins_per_epoch, labels=False) if len(s) > 1 else 0)
    train["ratio"] = train[f"train/{QUERIES}"] / train[f"train/{PARTICLES}"]
    table = train.groupby(["epoch", "part"]).agg(
        first_step=("global_step", "min"),
        steps=("global_step", "size"),
        seeds=(f"train/{QUERIES}", "median"),
        particles=(f"train/{PARTICLES}", "median"),
        short=("ratio", lambda r: (r < 1).mean()),
        ratio_min=("ratio", "min"),
    )
    val = rows[rows["key"] == "val/loss"].groupby("epoch")["value"].last()
    return table.join(val.rename("val_loss"), on="epoch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--max-epoch", type=int, default=5)
    args = parser.parse_args()
    for path in args.csv:
        print(f"\n{path}")
        print(shortage_table(path, max_epoch=args.max_epoch).round(3).to_string())


if __name__ == "__main__":
    main()
