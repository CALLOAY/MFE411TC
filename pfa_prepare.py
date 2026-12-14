from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET = "Y"
SEED = 42
REQUIRED_COLUMNS = {
    TARGET,
    "Times of using TFT-A grinding disk",
    "Times of using TFT-B grinding disk",
    "Use times of CF2-A grinding disc",
    "Use times of CF2-B grinding disc",
    "CF2 grinding length compensation value",
}


def clean_data(csv_path):
    data = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in {csv_path.name}: {', '.join(sorted(missing_columns))}")

    data = data.apply(pd.to_numeric, errors="raise")
    if data.isna().any().any() or data.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError(f"{csv_path.name} contains missing or infinite values.")
    if set(data[TARGET]) != {0, 1}:
        raise ValueError(f"{csv_path.name} must contain both 0 and 1 in the Y column.")

    cleaned = data.drop_duplicates()
    print(f"Input rows: {len(data):,} | Duplicates removed: {len(data) - len(cleaned):,}")
    return cleaned


def split_data(data):
    development, test = train_test_split(
        data, test_size=0.20, stratify=data[TARGET], random_state=SEED
    )
    # A quarter of the remaining 80% is about 20% of the full dataset.
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development[TARGET], random_state=SEED
    )
    return {"train": train, "validation": validation, "test": test}


def main():
    project = Path(__file__).resolve().parent
    data = clean_data(project / "Cut.csv")
    partitions = split_data(data)

    output_directory = project / "pfa_splits"
    output_directory.mkdir(exist_ok=True)
    for name, partition in partitions.items():
        destination = output_directory / f"{name}.csv"
        # Keep the same column names and order in every split for the validation script.
        partition.to_csv(destination, index=False, encoding="utf-8")
        print(f"{name}: {len(partition):,} rows, Y=1: {partition[TARGET].mean():.1%} | {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Data preparation failed: {error}") from error
