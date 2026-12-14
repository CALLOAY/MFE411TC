import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "Y"
SEED = 42
DEFAULT_SPLIT_DIRECTORY = Path(__file__).resolve().parent / "pfa_splits"
DEFAULT_FIGURE_DIRECTORY = Path(__file__).resolve().parent / "pfa_figures"
TFT_B_COUNTER = "Times of using TFT-B grinding disk"
CF2_B_COUNTER = "Use times of CF2-B grinding disc"
CHART_BLUE = "#2B96EE"
CHART_ORANGE = "#FF9F36"
BASELINE_SELECTION_RULE = (
    "Rank parameters by absolute training-set Spearman correlation with Y. "
    "Keep the leading group before the largest adjacent decrease; "
    "if several decreases tie, use the first."
)


def read_pfa_csv(csv_path):
    data = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_columns = {TARGET} - set(data.columns)
    if missing_columns:
        raise ValueError(f"{csv_path.name} is missing required columns: {sorted(missing_columns)}")
    data = data.apply(pd.to_numeric, errors="raise")
    if data.isna().any().any() or data.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError(f"{csv_path.name} contains missing or infinite values.")
    if set(data[TARGET]) != {0, 1}:
        raise ValueError(f"The Y column in {csv_path.name} must contain both 0 and 1.")
    return data


def split_raw_data(csv_path):
    data = read_pfa_csv(csv_path)
    unique_data = data.drop_duplicates()
    print(f"Rows read: {len(data)}. Exact duplicate rows removed: {len(data) - len(unique_data)}.")
    # Reserve the test rows first, then use a quarter of the remainder for validation.
    development, test = train_test_split(
        unique_data, test_size=0.20, stratify=unique_data[TARGET], random_state=SEED
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development[TARGET], random_state=SEED
    )
    return train, validation, test


def read_saved_split(directory, name, expected_columns=None):
    path = directory / f"{name}.csv"
    if not path.is_file():
        raise ValueError(
            f"Saved split not found: {path}. Use --split-directory or regenerate the splits with --export-splits."
        )
    data = read_pfa_csv(path)
    if expected_columns is not None and not data.columns.equals(expected_columns):
        raise ValueError(f"{path.name} must have the same columns as train.csv.")
    return data


def fit_and_score(train, validation, columns):
    # A pipeline fits the scaler on training rows and reuses it for validation.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000),
    )
    model.fit(train[columns], train[TARGET])
    scores = model.predict_proba(validation[columns])[:, 1]
    auc = roc_auc_score(validation[TARGET], scores)
    ap = average_precision_score(validation[TARGET], scores)
    print(f"{len(columns):2d} features | ROC AUC {auc:.4f} | Average precision {ap:.4f}")
    return model


def select_baseline_parameters(correlations):
    # This function receives training correlations only, before either model is evaluated.
    if correlations.empty or correlations.isna().any():
        raise ValueError("Baseline selection requires finite training-set correlations.")
    ranked = correlations.abs().sort_values(ascending=False, kind="stable")
    if len(ranked) == 1:
        return ranked.index.tolist(), 0.0
    values = ranked.tolist()
    gaps = [higher - lower for higher, lower in zip(values, values[1:])]
    largest_gap = max(gaps)
    if largest_gap == 0:
        raise ValueError(
            "All absolute training correlations are equal; the gap rule cannot define a restricted baseline."
        )
    selected_count = gaps.index(largest_gap) + 1
    return ranked.index[:selected_count].tolist(), largest_gap


def save_model_comparison(train, validation, test, runs, correlations, selection_gap, directory):
    from sklearn.metrics import confusion_matrix

    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    details = []
    for name, columns, model in runs:
        validation_scores = model.predict_proba(validation[columns])[:, 1]
        test_scores = model.predict_proba(test[columns])[:, 1]
        row = {
            "model": name,
            "n_parameters": len(columns),
            "validation_roc_auc": roc_auc_score(validation[TARGET], validation_scores),
            "validation_ap": average_precision_score(validation[TARGET], validation_scores),
            "test_roc_auc": roc_auc_score(test[TARGET], test_scores),
            "test_ap": average_precision_score(test[TARGET], test_scores),
        }
        rows.append(row)
        details.append({
            **row,
            "parameters": columns,
            "test_confusion_matrix": confusion_matrix(
                test[TARGET], (test_scores >= 0.50).astype(int), labels=[0, 1]
            ).tolist(),
        })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(directory / "model_comparison.csv", index=False, float_format="%.10f")
    baseline_columns = runs[0][1]
    ranked = correlations.abs().sort_values(ascending=False, kind="stable")
    screening = pd.DataFrame({
        "rank": range(1, len(ranked) + 1),
        "parameter": ranked.index,
        "training_spearman": correlations.loc[ranked.index].to_numpy(),
        "absolute_training_spearman": ranked.to_numpy(),
        "selected_for_baseline": ranked.index.isin(baseline_columns),
    })
    screening.to_csv(directory / "training_screening.csv", index=False, float_format="%.10f")
    metadata = {
        "split_seed": SEED,
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "baseline_selection": {
            "rule": BASELINE_SELECTION_RULE,
            "data_used": "training set only",
            "largest_adjacent_gap": selection_gap,
            "parameters": baseline_columns,
        },
        "model_settings": {
            "scaler": "StandardScaler fitted separately on each model's training inputs",
            "C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 1000,
        },
        "test_classification_threshold": 0.50,
        "confusion_matrix_order": {"rows": [0, 1], "columns": [0, 1]},
        "models": details,
    }
    with (directory / "model_comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)

    print("\n6. Baseline and full-model comparison (same training, validation and test sets)")
    print(comparison.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nComparison and training-screening tables saved to {directory.resolve()}")


def save_figure(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")


def plot_correlations(plt, train, spearman, directory):
    pearson = train[spearman.index].corrwith(train[TARGET], method="pearson")
    order = spearman.abs().sort_values().index
    positions = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.barh([p - 0.18 for p in positions], pearson[order], 0.34, color=CHART_BLUE, label="Pearson (linear)")
    ax.barh([p + 0.18 for p in positions], spearman[order], 0.34, color=CHART_ORANGE, label="Spearman (rank)")
    ax.set_yticks(positions, labels=order)
    ax.axvline(0, color="#354252", linewidth=0.8)
    ax.set_xlabel("Correlation coefficient (positive means higher values are associated with Y = 1)")
    ax.margins(x=0.09)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save_figure(fig, directory / "01_xy_correlations.png")
    plt.close(fig)


def plot_parameter_rates(plt, train, test, parameters, directory):
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    n_columns = min(2, len(parameters))
    n_rows = (len(parameters) + n_columns - 1) // n_columns
    fig, grid = plt.subplots(
        n_rows, n_columns, figsize=(5.8 * n_columns, 4.7 * n_rows),
        squeeze=False, sharey=True, layout="constrained",
    )
    axes = grid.ravel()
    axis_labels = {CF2_B_COUNTER: "CF2-B use count", TFT_B_COUNTER: "TFT-B use count"}
    print("\nObserved Y = 1 proportions by training quartile (train and test):")
    for ax, feature in zip(axes, parameters):
        label = axis_labels.get(feature, feature)
        cut_points = train[feature].quantile([0.25, 0.5, 0.75]).unique()
        bins = [-np.inf, *cut_points, np.inf]
        positions = np.arange(len(bins) - 1)
        edges = [f"{x:,.2f}".rstrip("0").rstrip(".") for x in cut_points]
        band_labels = (
            [f"≤ {edges[0]}", *[f"({low}, {high}]" for low, high in zip(edges, edges[1:])],
             f"> {edges[-1]}"] if edges else ["All counts"]
        )
        print(f"{label} cut points: {', '.join(edges)}")

        for data, name, offset, color in [
            (train, "Training", -0.19, CHART_BLUE),
            (test, "Test", 0.19, CHART_ORANGE),
        ]:
            groups = pd.cut(data[feature], bins, labels=False)
            summary = data.groupby(groups)[TARGET].agg(["size", "mean"]).reindex(positions)
            bars = ax.bar(positions + offset, summary["mean"], 0.35, color=color, label=name)
            for bar, count, rate in zip(bars, summary["size"], summary["mean"]):
                if pd.notna(rate):
                    ax.annotate(
                        f"{rate:.1%}\nn={int(count)}",
                        (bar.get_x() + bar.get_width() / 2, rate),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9,
                    )
            print(f"  {name}: " + ", ".join(
                f"{rate:.1%} (n={int(count)})" if pd.notna(rate) else "n=0"
                for count, rate in zip(summary["size"], summary["mean"])
            ))

        ax.set_xticks(positions, labels=band_labels, fontsize=9)
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    for ax in grid[:, 0]:
        ax.set_ylabel("Share of records with Y = 1")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for ax in axes[len(parameters):]:
        ax.set_visible(False)
    axes[0].set_ylim(0, 1.06)
    axes[min(1, len(parameters) - 1)].legend(loc="upper left")
    save_figure(fig, directory / "02_defect_rate_by_disc_use.png")
    plt.close(fig)


def plot_feature_importance(plt, auc_drop, auc_drop_std, directory):
    effects = auc_drop.nlargest(8).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(
        effects.index, effects.values, color=CHART_BLUE, xerr=auc_drop_std.loc[effects.index],
        error_kw={"ecolor": "#354252", "capsize": 3},
    )
    ax.axvline(0, color="#354252", linewidth=0.8)
    ax.set_xlabel("Mean drop in ROC AUC after shuffling the feature")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save_figure(fig, directory / "03_permutation_importance.png")
    plt.close(fig)


def evaluate_test(train, test, model, columns, selected_parameters, correlations, auc_drop, auc_drop_std, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    directory.mkdir(parents=True, exist_ok=True)
    labels = test[TARGET]
    threshold = 0.5
    scores = model.predict_proba(test[columns])[:, 1]
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    print(f"\n7. Full-model final test evaluation ({len(test)} held-out rows)")
    print(f"Logistic regression | ROC AUC {auc:.4f} | Average precision {ap:.4f}")
    print(f"Confusion matrix at score threshold {threshold:.2f}: {matrix.tolist()}")

    fig, ax = plt.subplots(figsize=(4.6, 4.5), layout="constrained")
    display = ConfusionMatrixDisplay(matrix, display_labels=["Y = 0", "Y = 1"])
    display.plot(
        ax=ax, colorbar=False, cmap="Blues", values_format="d",
        im_kw={"vmin": 0, "vmax": int((labels == 0).sum())},
    )
    ax.set_title(f"Test confusion matrix | Threshold = {threshold:.2f} | n = {len(test)}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    save_figure(fig, directory / "04_confusion_matrices.png")
    plt.close(fig)

    plot_correlations(plt, train, correlations, directory)
    plot_parameter_rates(plt, train, test, selected_parameters, directory)
    plot_feature_importance(plt, auc_drop, auc_drop_std, directory)
    print(f"\nSaved four figures to {directory.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare full-input and training-screened baseline logistic regression on the PFA data splits."
    )
    parser.add_argument(
        "csv_path", nargs="?", type=Path,
        help="Optional path to the original Cut.csv to regenerate the split",
    )
    parser.add_argument(
        "--split-directory", type=Path, metavar="DIRECTORY",
        help="Folder with the saved CSV splits (default: pfa_splits next to this script)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export-splits", type=Path, metavar="DIRECTORY",
        help="Write train.csv, validation.csv, and test.csv to DIRECTORY and exit",
    )
    mode.add_argument(
        "--final-output", type=Path, metavar="DIRECTORY",
        help="Write final test figures to DIRECTORY (default: pfa_figures next to this script)",
    )
    args = parser.parse_args()

    if args.csv_path is not None and args.split_directory is not None:
        parser.error("Use either a raw CSV path or --split-directory.")
    if args.export_splits is not None and args.csv_path is None:
        parser.error("--export-splits requires the path to the original Cut.csv.")

    split_directory = args.split_directory or DEFAULT_SPLIT_DIRECTORY
    test = None
    try:
        if args.csv_path is None:
            print(f"1. Read saved splits from {split_directory.resolve()}")
            train = read_saved_split(split_directory, "train")
            validation = read_saved_split(split_directory, "validation", train.columns)
        else:
            print(f"1. Clean and split the original CSV: {args.csv_path.resolve()}")
            train, validation, test = split_raw_data(args.csv_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print("\n2. Data split summary")
    test_summary = "saved for final evaluation" if test is None else f"{len(test)} reserved"
    print(f"Training: {len(train)} | Validation: {len(validation)} | Test: {test_summary}")

    if args.export_splits is not None:
        partitions = {"train": train, "validation": validation, "test": test}
        paths = {name: args.export_splits / f"{name}.csv" for name in partitions}
        if any(path.resolve() == args.csv_path.resolve() for path in paths.values()):
            parser.error("The export directory would overwrite the input CSV.")
        args.export_splits.mkdir(parents=True, exist_ok=True)
        # Keep the original columns and values. The model fits its scaler on training data later.
        for name, partition in partitions.items():
            partition.to_csv(paths[name], index=False, encoding="utf-8")
            print(f"Wrote {len(partition)} rows to {paths[name]}")
        return

    print("\n3. Rank the features by training-set Spearman correlation with Y")
    training_features = train.drop(columns=TARGET)
    has_variation = training_features.nunique() > 1
    usable_columns = training_features.columns[has_variation].tolist()
    constant_columns = training_features.columns[~has_variation].tolist()
    print("Constant columns removed:", ", ".join(constant_columns) or "none")
    correlations = train[usable_columns].corrwith(train[TARGET], method="spearman")
    print(correlations.sort_values(key=abs, ascending=False).to_string(float_format="{:+.3f}".format))
    try:
        baseline_columns, selection_gap = select_baseline_parameters(correlations)
    except ValueError as error:
        parser.error(str(error))
    print(f"\nBaseline selection rule: {BASELINE_SELECTION_RULE}")
    print(f"Largest adjacent absolute-correlation decrease: {selection_gap:.6f}")
    print(f"Selected {len(baseline_columns)} baseline parameter(s), using training data only:")
    for column in baseline_columns:
        print(f"  {column}: Spearman {correlations[column]:+.6f}")

    print("\n4. Fit logistic regression on all nonconstant process parameters")
    print("Validation performance:")
    model = fit_and_score(train, validation, usable_columns)
    print("Training-screened baseline validation performance:")
    baseline_model = fit_and_score(train, validation, baseline_columns)

    print("\n5. Logistic regression permutation importance on the validation set")
    # Shuffle one column at a time and measure the average drop in ROC AUC.
    importance = permutation_importance(
        model,
        validation[usable_columns],
        validation[TARGET],
        scoring="roc_auc",
        n_repeats=20,
        random_state=SEED,
    )
    auc_drop = pd.Series(importance.importances_mean, index=usable_columns)
    print(auc_drop.sort_values(ascending=False).to_string(float_format="{:+.3f}".format))
    auc_drop_std = pd.Series(importance.importances_std, index=usable_columns)
    if test is None:
        try:
            test = read_saved_split(split_directory, "test", train.columns)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    figure_directory = args.final_output or DEFAULT_FIGURE_DIRECTORY
    save_model_comparison(
        train, validation, test,
        [
            ("Training-screened baseline", baseline_columns, baseline_model),
            ("All usable parameters", usable_columns, model),
        ],
        correlations, selection_gap, figure_directory,
    )
    evaluate_test(
        train, test, model, usable_columns, baseline_columns,
        correlations, auc_drop, auc_drop_std, figure_directory,
    )


if __name__ == "__main__":
    main()
