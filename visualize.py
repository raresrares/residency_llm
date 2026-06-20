"""
visualize.py — Publication-quality figures and statistical analysis.

All plotting and stat routines from the original notebook, cleaned up and
importable.  Every plot function accepts a ``save_path`` kwarg.
"""

from __future__ import annotations

import ast
import os
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Matplotlib defaults
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-paper")
sns.set_palette("husl")
plt.rcParams.update(
    {
        "figure.figsize": (12, 8),
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 16,
    }
)


# ---------------------------------------------------------------------------
# Data loading / preparation
# ---------------------------------------------------------------------------

def parse_answers(answer_str: Any) -> list[str]:
    """Parse a stored answer string into a list of letters."""
    if pd.isna(answer_str):
        return []
    s = str(answer_str)
    if s.startswith("["):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            pass
    cleaned = s.strip("[]").replace("'", "").replace('"', "")
    return [a.strip().upper() for a in cleaned.split(",") if a.strip()]


def load_and_prepare(
    csv_files: dict[str, str] | str,
) -> pd.DataFrame:
    """
    Load one or more result CSVs and enrich with derived columns.

    Parameters
    ----------
    csv_files : dict or str
        ``{"Model Name": "path.csv"}`` or a single path string.
    """
    if isinstance(csv_files, (str, Path)):
        csv_files = {"Model": str(csv_files)}

    dfs = []
    for model_name, csv_path in csv_files.items():
        df = pd.read_csv(csv_path)
        if "model" not in df.columns:
            df["model"] = model_name
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    df["correct_answers_list"] = df["correct_answers"].apply(parse_answers)
    df["predicted_answers_list"] = df["predicted_answers"].apply(parse_answers)
    df["num_correct_answers"] = df["correct_answers_list"].apply(len)
    df["num_predicted_answers"] = df["predicted_answers_list"].apply(len)

    df["question_type"] = df["num_correct_answers"].apply(
        lambda x: "Single Answer" if x == 1 else "Multiple Answers"
    )

    df["error_type"] = "Correct"
    mask_wrong = ~df["is_correct"]
    df.loc[mask_wrong & (df["num_predicted_answers"] > df["num_correct_answers"]),
           "error_type"] = "Too Many Answers"
    df.loc[mask_wrong & (df["num_predicted_answers"] < df["num_correct_answers"]),
           "error_type"] = "Too Few Answers"
    df.loc[mask_wrong & (df["num_predicted_answers"] == df["num_correct_answers"]),
           "error_type"] = "Wrong Answer(s)"

    return df


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-model summary for the article."""
    rows = []
    for model in df["model"].unique():
        m = df[df["model"] == model]
        row: dict[str, Any] = {
            "Model": model,
            "N": len(m),
            "Correct": int(m["is_correct"].sum()),
            "Accuracy (%)": round(m["is_correct"].mean() * 100, 2),
            "Single-Ans Acc (%)": round(
                m[m["question_type"] == "Single Answer"]["is_correct"].mean() * 100, 2
            ),
            "Multi-Ans Acc (%)": round(
                m[m["question_type"] == "Multiple Answers"]["is_correct"].mean() * 100, 2
            ),
        }
        for year in sorted(m["year"].unique()):
            row[f"{year} (%)"] = round(
                m[m["year"] == year]["is_correct"].mean() * 100, 2
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def statistical_analysis(df: pd.DataFrame) -> None:
    """Print CI + pairwise McNemar tests (paired, same questions)."""
    try:
        from statsmodels.stats.contingency_tables import mcnemar as _mcnemar

        def _run_mcnemar(table):
            """Wrapper around statsmodels mcnemar."""
            n10, n01 = table[0][1], table[1][0]
            # Use exact binomial when discordant pairs < 25
            use_exact = (n10 + n01) < 25
            result = _mcnemar(table, exact=use_exact, correction=not use_exact)
            return result.statistic, result.pvalue

    except ImportError:
        # Fallback: manual McNemar with scipy chi2
        from scipy.stats import chi2 as _chi2

        def _run_mcnemar(table):
            n10, n01 = table[0][1], table[1][0]
            if (n10 + n01) == 0:
                return 0.0, 1.0
            # With continuity correction
            stat = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
            p = 1 - _chi2.cdf(stat, df=1)
            return stat, p

    models = df["model"].unique()
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS")
    print("=" * 70)

    print("\n1.  Per-model accuracy + 95 % CI")
    print("-" * 50)
    for model in models:
        m = df[df["model"] == model]
        acc = m["is_correct"].mean() * 100
        n = len(m)
        ci = 1.96 * np.sqrt((acc / 100 * (1 - acc / 100)) / n) * 100
        print(f"  {model:30s}  {acc:5.2f}%  ± {ci:.2f}  (n={n})")

    if len(models) > 1:
        print("\n2.  Pairwise McNemar tests (paired on same questions)")
        print("-" * 70)
        for i, m1 in enumerate(models):
            for m2 in models[i + 1 :]:
                df1 = df[df["model"] == m1].set_index("question_id")["is_correct"]
                df2 = df[df["model"] == m2].set_index("question_id")["is_correct"]
                common = df1.index.intersection(df2.index)

                if len(common) == 0:
                    print(f"  {m1} vs {m2}: no shared questions — skipped")
                    continue

                a = df1.loc[common].values.astype(bool)
                b = df2.loc[common].values.astype(bool)

                # McNemar contingency table
                n11 = int(( a &  b).sum())  # both correct
                n10 = int(( a & ~b).sum())  # only A correct
                n01 = int((~a &  b).sum())  # only B correct
                n00 = int((~a & ~b).sum())  # both wrong

                table = [[n11, n10], [n01, n00]]
                stat, pval = _run_mcnemar(table)

                sig = "SIG" if pval < 0.05 else "n.s."
                print(
                    f"  {m1} vs {m2}:  "
                    f"only_A={n10}  only_B={n01}  "
                    f"stat={stat:.3f}  p={pval:.4f}  [{sig}]  "
                    f"(n={len(common)} shared Qs)"
                )

    print("\n3.  Single vs Multiple answer accuracy")
    print("-" * 50)
    for model in models:
        m = df[df["model"] == model]
        sa = m[m["question_type"] == "Single Answer"]["is_correct"].mean() * 100
        ma = m[m["question_type"] == "Multiple Answers"]["is_correct"].mean() * 100
        print(f"  {model:30s}  single={sa:5.2f}%  multi={ma:5.2f}%  Δ={sa - ma:+.2f}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, path):
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")


def plot_model_comparison(df, save_path=None):
    """Fig 1 — overall accuracy bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    acc = (
        df.groupby("model")["is_correct"]
        .agg(["mean", "count"])
        .reset_index()
        .assign(mean=lambda d: d["mean"] * 100)
        .sort_values("mean", ascending=False)
    )
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(acc)))
    bars = ax.bar(range(len(acc)), acc["mean"], color=colors, edgecolor="black", lw=1.5)
    ax.set_xticks(range(len(acc)))
    ax.set_xticklabels(acc["model"], rotation=45, ha="right")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Overall Model Performance on Romanian Medical Exam",
                 fontweight="bold", pad=20)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3, ls="--")
    for bar, row in zip(bars, acc.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{row.mean:.1f}%\n(n={row.count})",
                ha="center", va="bottom", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_question_type_performance(df, save_path=None):
    """Fig 2 — grouped bar: single vs multi."""
    fig, ax = plt.subplots(figsize=(12, 6))
    models = df["model"].unique()
    x = np.arange(len(models))
    w = 0.35
    sa = [df[(df["model"] == m) & (df["question_type"] == "Single Answer")]["is_correct"].mean() * 100
          for m in models]
    ma = [df[(df["model"] == m) & (df["question_type"] == "Multiple Answers")]["is_correct"].mean() * 100
          for m in models]
    ax.bar(x - w / 2, sa, w, label="Single Answer", color="#3498db", edgecolor="black", lw=1.5)
    ax.bar(x + w / 2, ma, w, label="Multiple Answers", color="#e74c3c", edgecolor="black", lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Single vs Multiple Answer Questions", fontweight="bold", pad=20)
    ax.legend()
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3, ls="--")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_temporal_trends(df, save_path=None):
    """Fig 3 — line plot of accuracy by year."""
    fig, ax = plt.subplots(figsize=(12, 7))
    models = df["model"].unique()
    years = sorted(df["year"].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
    for i, model in enumerate(models):
        m = df[df["model"] == model]
        acc = [m[m["year"] == y]["is_correct"].mean() * 100 if len(m[m["year"] == y]) else np.nan
               for y in years]
        ax.plot(years, acc, marker=markers[i % len(markers)], lw=2.5,
                ms=10, label=model, color=colors[i])
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Performance Trends Across Exam Years", fontweight="bold", pad=20)
    ax.legend(loc="best")
    ax.set_ylim(0, 100)
    ax.set_xticks(years)
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_error_distribution(df, save_path=None):
    """Fig 4 — stacked bar of error types."""
    fig, ax = plt.subplots(figsize=(12, 7))
    models = df["model"].unique()
    etypes = ["Correct", "Wrong Answer(s)", "Too Many Answers", "Too Few Answers"]
    data = []
    for model in models:
        m = df[df["model"] == model]
        ec = m["error_type"].value_counts()
        total = len(m)
        data.append([ec.get(e, 0) / total * 100 for e in etypes])
    data = np.array(data).T
    x = np.arange(len(models))
    cmap = ["#2ecc71", "#9b59b6", "#e74c3c", "#f39c12"]
    bottom = np.zeros(len(models))
    for i, (et, c) in enumerate(zip(etypes, cmap)):
        ax.bar(x, data[i], bottom=bottom, label=et, color=c, edgecolor="black", lw=1)
        bottom += data[i]
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_ylabel("Percentage (%)", fontweight="bold")
    ax.set_title("Error Pattern Distribution", fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1))
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3, ls="--")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_answer_distribution(df, save_path=None):
    """Fig 5 — correct-answer letter distribution + model predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    letters = ["A", "B", "C", "D", "E"]

    # Left: correct distribution
    all_correct = [l for a in df["correct_answers_list"] for l in a]
    cc = Counter(all_correct)
    vals = [cc.get(l, 0) for l in letters]
    axes[0].bar(letters, vals, color="#3498db", alpha=0.7, edgecolor="black", lw=1.5)
    axes[0].set_title("Correct Answer Distribution", fontweight="bold")
    axes[0].set_ylabel("Frequency", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3, ls="--")
    total = sum(vals)
    for i, v in enumerate(vals):
        axes[0].text(i, v + max(vals) * 0.02,
                     f"{v}\n({v / total * 100:.1f}%)", ha="center", fontweight="bold")

    # Right: per-model predictions
    models = df["model"].unique()
    x = np.arange(len(letters))
    w = 0.8 / max(len(models), 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
    for j, model in enumerate(models):
        m = df[df["model"] == model]
        preds = [l for a in m["predicted_answers_list"] for l in a]
        pf = Counter(preds)
        axes[1].bar(x + j * w, [pf.get(l, 0) for l in letters], w,
                    label=model, color=colors[j], edgecolor="black", lw=1)
    axes[1].set_xticks(x + w * (len(models) - 1) / 2)
    axes[1].set_xticklabels(letters)
    axes[1].set_title("Model Prediction Distribution", fontweight="bold")
    axes[1].set_ylabel("Frequency", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3, ls="--")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_difficulty_heatmap(df, save_path=None):
    """Fig 6 — accuracy by year × num-correct-answers."""
    models = df["model"].unique()
    n = len(models)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(6 * max(n, 1), 6), squeeze=False)
    for idx, model in enumerate(models):
        m = df[df["model"] == model]
        if m["year"].nunique() > 1 and m["num_correct_answers"].nunique() > 1:
            pivot = m.pivot_table("is_correct", "num_correct_answers", "year", "mean") * 100
            sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn",
                        vmin=0, vmax=100, linewidths=1, linecolor="gray",
                        ax=axes[0][idx], annot_kws={"fontsize": 10, "fontweight": "bold"})
        axes[0][idx].set_title(f"{model}", fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_dashboard(df, save_path=None):
    """Fig 7 — 4-panel dashboard."""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
    models = df["model"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    # (A) Overall accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    ma = df.groupby("model")["is_correct"].mean().sort_values(ascending=False) * 100
    ax1.barh(range(len(ma)), ma.values, color=colors[:len(ma)], edgecolor="black", lw=1.5)
    ax1.set_yticks(range(len(ma)))
    ax1.set_yticklabels(ma.index)
    ax1.set_xlabel("Accuracy (%)", fontweight="bold")
    ax1.set_title("(A) Overall Accuracy", fontweight="bold", loc="left")
    ax1.set_xlim(0, 100)
    for i, v in enumerate(ma.values):
        ax1.text(v + 1, i, f"{v:.1f}%", va="center", fontweight="bold")

    # (B) Question type
    ax2 = fig.add_subplot(gs[0, 1])
    qt = df.groupby(["model", "question_type"])["is_correct"].mean().unstack() * 100
    x = np.arange(len(models))
    w = 0.35
    ax2.bar(x - w / 2, qt["Single Answer"], w, label="Single", color="#3498db", edgecolor="black")
    ax2.bar(x + w / 2, qt["Multiple Answers"], w, label="Multiple", color="#e74c3c", edgecolor="black")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha="right")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(B) By Question Type", fontweight="bold", loc="left")
    ax2.legend()
    ax2.set_ylim(0, 100)

    # (C) Error types
    ax3 = fig.add_subplot(gs[1, 0])
    ed = df.groupby(["model", "error_type"]).size().unstack(fill_value=0)
    (ed.div(ed.sum(axis=1), axis=0) * 100).plot(
        kind="bar", stacked=True, ax=ax3,
        color=["#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"], edgecolor="black", lw=1)
    ax3.set_ylabel("Percentage (%)")
    ax3.set_title("(C) Error Distribution", fontweight="bold", loc="left")
    ax3.legend(title="Error Type", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha="right")

    # (D) Year trends
    ax4 = fig.add_subplot(gs[1, 1])
    years = sorted(df["year"].unique())
    for i, model in enumerate(models):
        m = df[df["model"] == model]
        acc = [m[m["year"] == y]["is_correct"].mean() * 100 for y in years]
        ax4.plot(years, acc, marker="o", lw=2, ms=8, label=model, color=colors[i])
    ax4.set_xlabel("Year")
    ax4.set_ylabel("Accuracy (%)")
    ax4.set_title("(D) Trends Over Years", fontweight="bold", loc="left")
    ax4.legend()
    ax4.set_ylim(0, 100)
    ax4.set_xticks(years)

    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Convenience: generate everything
# ---------------------------------------------------------------------------

def generate_all_figures(
    csv_files: dict[str, str] | str,
    output_dir: str | Path = "article_figures",
) -> pd.DataFrame:
    """Load data, print stats, produce all 7 figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(csv_files)
    print(f"[visualize] {len(df)} rows, {df['model'].nunique()} model(s)")

    st = summary_table(df)
    print("\n" + st.to_string(index=False))
    st.to_csv(output_dir / "summary_statistics.csv", index=False)

    statistical_analysis(df)

    j = str(output_dir)
    plot_model_comparison(df, f"{j}/fig1_model_comparison.png")
    plot_question_type_performance(df, f"{j}/fig2_question_types.png")
    plot_temporal_trends(df, f"{j}/fig3_temporal_trends.png")
    plot_error_distribution(df, f"{j}/fig4_error_distribution.png")
    plot_answer_distribution(df, f"{j}/fig5_answer_distribution.png")
    plot_difficulty_heatmap(df, f"{j}/fig6_difficulty_heatmap.png")
    plot_dashboard(df, f"{j}/fig7_dashboard.png")

    print(f"\n[visualize] All figures → {output_dir}/")
    return df
