import argparse
import glob
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


plt.style.use("bmh")
sns.set_context("paper", font_scale=1.15)


def parse_args():
    parser = argparse.ArgumentParser(description="Генерация markdown-отчета по sweep CSV.")
    parser.add_argument("--csv", help="Путь к CSV-файлу sweep-результатов.")
    parser.add_argument("--output-dir", help="Папка для markdown-отчета и графиков.")
    parser.add_argument("--top-k", type=int, default=5, help="Сколько лучших Liquid HNSW конфигураций показать.")
    return parser.parse_args()


def get_latest_csv(base_dir="."):
    files = glob.glob(os.path.join(base_dir, "global_sweep_report_*.csv"))
    if not files:
        raise FileNotFoundError("CSV-файл global_sweep_report_*.csv не найден.")
    return max(files, key=os.path.getctime)


def load_results(csv_path):
    df = pd.read_csv(csv_path)
    numeric_columns = [
        "Neurons",
        "M_Links",
        "Beta",
        "Optimizer_Neurons",
        "Generations",
        "Population_Size",
        "Train_Length",
        "Test_Length",
        "Transient",
        "MSE_Liquid_HNSW",
        "MSE_Classical_ESN",
        "Improvement_Percent",
        "Avalanche_Tau",
        "Avalanche_KS",
        "Avalanche_Count",
        "Covariance_Alpha",
        "Optimizer_Final_Loss",
        "Execution_Time_Sec",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "Status" not in df.columns:
        df["Status"] = "ok"
    return df


def mse_long_table(df):
    rows = []
    for _, row in df.iterrows():
        if pd.notna(row.get("MSE_Classical_ESN")):
            rows.append({
                "Task": row["Task"],
                "Model_Type": "Classical_ESN",
                "MSE": row["MSE_Classical_ESN"],
                "Neurons": row["Neurons"],
                "Artifacts_Dir": row.get("Artifacts_Dir", ""),
            })
        if pd.notna(row.get("MSE_Liquid_HNSW")):
            rows.append({
                "Task": row["Task"],
                "Model_Type": "Liquid_HNSW",
                "MSE": row["MSE_Liquid_HNSW"],
                "Neurons": row["Neurons"],
                "Artifacts_Dir": row.get("Artifacts_Dir", ""),
            })
    return pd.DataFrame(rows)


def create_mse_chart(df, output_dir):
    long_df = mse_long_table(df[df["Status"] == "ok"])
    if long_df.empty:
        return None

    best = long_df.loc[long_df.groupby(["Task", "Model_Type"])["MSE"].idxmin()]
    plt.figure(figsize=(10, 6))
    sns.barplot(data=best, x="Task", y="MSE", hue="Model_Type", palette=["#d95f02", "#1b9e77"])
    plt.yscale("log")
    plt.title("Лучший Test MSE по задачам")
    plt.xlabel("Задача")
    plt.ylabel("MSE, логарифмическая шкала")
    plt.legend(title="Модель")
    plt.tight_layout()
    path = output_dir / "mse_comparison.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def create_improvement_chart(df, output_dir):
    liquid = df[(df["Status"] == "ok") & (df["Model_Type"] == "Liquid_HNSW")].copy()
    liquid = liquid.dropna(subset=["Improvement_Percent"])
    if liquid.empty:
        return None

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=liquid, x="Task", y="Improvement_Percent", color="#80b1d3")
    sns.stripplot(data=liquid, x="Task", y="Improvement_Percent", color="#1f1f1f", alpha=0.65)
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1)
    plt.title("Распределение улучшения Liquid HNSW относительно ESN")
    plt.xlabel("Задача")
    plt.ylabel("Улучшение, %")
    plt.tight_layout()
    path = output_dir / "improvement_distribution.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def create_criticality_chart(df, output_dir):
    liquid = df[(df["Status"] == "ok") & (df["Model_Type"] == "Liquid_HNSW")].copy()
    liquid = liquid.dropna(subset=["Avalanche_Tau", "MSE_Liquid_HNSW"])
    if liquid.empty:
        return None

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=liquid,
        x="Avalanche_Tau",
        y="MSE_Liquid_HNSW",
        hue="Task",
        style="Geometry",
        size="Neurons",
        sizes=(60, 220),
        alpha=0.85,
    )
    plt.axvline(1.5, color="red", linestyle="--", linewidth=1, label="tau = 1.5")
    plt.yscale("log")
    plt.title("Связь лавинной критичности и ошибки Liquid HNSW")
    plt.xlabel("Avalanche Tau")
    plt.ylabel("Liquid HNSW MSE")
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.tight_layout()
    path = output_dir / "criticality_scatter.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def best_mse_summary(df):
    long_df = mse_long_table(df[df["Status"] == "ok"])
    if long_df.empty:
        return pd.DataFrame()

    best = long_df.loc[long_df.groupby(["Task", "Model_Type"])["MSE"].idxmin()]
    pivot = best.pivot(index="Task", columns="Model_Type", values="MSE")
    if {"Classical_ESN", "Liquid_HNSW"}.issubset(pivot.columns):
        pivot["Improvement (%)"] = (
            (pivot["Classical_ESN"] - pivot["Liquid_HNSW"]) / pivot["Classical_ESN"] * 100
        )
    return pivot.reset_index()


def top_liquid_configs(df, top_k):
    liquid = df[(df["Status"] == "ok") & (df["Model_Type"] == "Liquid_HNSW")].copy()
    liquid = liquid.dropna(subset=["MSE_Liquid_HNSW"])
    if liquid.empty:
        return pd.DataFrame()

    columns = [
        "Task",
        "Neurons",
        "Geometry",
        "M_Links",
        "Beta",
        "Plasticity_Mode",
        "Reg_Type",
        "MSE_Liquid_HNSW",
        "MSE_Classical_ESN",
        "Improvement_Percent",
        "Avalanche_Tau",
        "Covariance_Alpha",
        "Artifacts_Dir",
    ]
    return liquid.nsmallest(top_k, "MSE_Liquid_HNSW")[columns]


def build_paired_comparison(df):
    liquid = df[(df["Status"] == "ok") & (df["Model_Type"] == "Liquid_HNSW")].copy()
    liquid = liquid.dropna(subset=["MSE_Liquid_HNSW"])
    if liquid.empty:
        return pd.DataFrame()

    baseline_rows = df[(df["Status"] == "ok") & (df["Model_Type"] == "Classical_ESN")].copy()
    baseline_lookup = {}
    if not baseline_rows.empty:
        baseline_rows = baseline_rows.dropna(subset=["MSE_Classical_ESN"])
        for _, row in baseline_rows.iterrows():
            key = (row["Task"], row["Neurons"], row.get("Test_Length"), row.get("Transient"))
            baseline_lookup[key] = row["MSE_Classical_ESN"]

    rows = []
    for _, row in liquid.iterrows():
        baseline_mse = row.get("MSE_Classical_ESN")
        baseline_source = "embedded"

        if pd.isna(baseline_mse):
            key = (row["Task"], row["Neurons"], row.get("Test_Length"), row.get("Transient"))
            baseline_mse = baseline_lookup.get(key)
            baseline_source = "baseline_row"

        if pd.isna(baseline_mse):
            continue

        liquid_mse = row["MSE_Liquid_HNSW"]
        delta_mse = baseline_mse - liquid_mse
        improvement = delta_mse / baseline_mse * 100 if baseline_mse > 0 else float("nan")

        rows.append({
            "Task": row["Task"],
            "Neurons": row["Neurons"],
            "Geometry": row.get("Geometry"),
            "M_Links": row.get("M_Links"),
            "Beta": row.get("Beta"),
            "Plasticity_Mode": row.get("Plasticity_Mode"),
            "Reg_Type": row.get("Reg_Type"),
            "Liquid_MSE": liquid_mse,
            "ESN_MSE": baseline_mse,
            "Delta_MSE_ESN_minus_Liquid": delta_mse,
            "Improvement_Percent": improvement,
            "Baseline_Source": baseline_source,
            "Liquid_Artifacts_Dir": row.get("Artifacts_Dir", ""),
        })

    return pd.DataFrame(rows)


def save_paired_comparison(df, output_dir):
    comparison = build_paired_comparison(df)
    if comparison.empty:
        return comparison, None

    path = output_dir / "paired_model_comparison.csv"
    comparison.to_csv(path, index=False, encoding="utf-8")
    return comparison, path


def write_markdown_report(df, csv_path, output_dir, plots, top_k, paired_comparison, paired_csv_path):
    report_path = output_dir / "summary_report.md"
    ok = df[df["Status"] == "ok"]
    failed = df[df["Status"] != "ok"]
    summary = best_mse_summary(df)
    top_configs = top_liquid_configs(df, top_k)

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# Отчет по sweep-экспериментам\n\n")
        file.write(f"Дата генерации: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n\n")
        file.write(f"Источник данных: `{Path(csv_path).name}`\n\n")
        file.write("## Общая сводка\n\n")
        file.write(f"Всего строк в CSV: **{len(df)}**\n\n")
        file.write(f"Успешных запусков: **{len(ok)}**\n\n")
        file.write(f"Неуспешных/служебных строк: **{len(failed)}**\n\n")

        file.write("## Лучший MSE по задачам\n\n")
        if summary.empty:
            file.write("Нет успешных запусков с MSE.\n\n")
        else:
            display_summary = summary.copy()
            for column in display_summary.columns:
                if column != "Task":
                    display_summary[column] = display_summary[column].map(
                        lambda value: f"{value:.6g}" if pd.notna(value) else ""
                    )
            file.write(display_summary.to_markdown(index=False))
            file.write("\n\n")

        file.write("## Графики\n\n")
        for title, path in plots.items():
            if path is not None:
                file.write(f"### {title}\n\n")
                file.write(f"![{title}]({path.name})\n\n")

        file.write("## Парное сравнение Liquid HNSW и Classical ESN\n\n")
        if paired_comparison.empty:
            file.write("Нет Liquid HNSW строк, для которых можно построить парное сравнение с ESN.\n\n")
        else:
            wins = int((paired_comparison["Improvement_Percent"] > 0).sum())
            total = len(paired_comparison)
            mean_improvement = paired_comparison["Improvement_Percent"].mean()
            file.write(
                f"Liquid HNSW лучше ESN в **{wins}/{total}** парных сравнений. "
                f"Среднее улучшение: **{mean_improvement:.2f}%**.\n\n"
            )
            if paired_csv_path is not None:
                file.write(f"Полная таблица сохранена в `{paired_csv_path.name}`.\n\n")

            comparison_preview = paired_comparison.nsmallest(min(top_k, total), "Liquid_MSE").copy()
            for column in [
                "Liquid_MSE",
                "ESN_MSE",
                "Delta_MSE_ESN_minus_Liquid",
                "Improvement_Percent",
            ]:
                comparison_preview[column] = comparison_preview[column].map(
                    lambda value: f"{value:.6g}" if pd.notna(value) else ""
                )
            preview_columns = [
                "Task",
                "Neurons",
                "Geometry",
                "M_Links",
                "Beta",
                "Liquid_MSE",
                "ESN_MSE",
                "Improvement_Percent",
                "Baseline_Source",
            ]
            file.write(comparison_preview[preview_columns].to_markdown(index=False))
            file.write("\n\n")

        file.write(f"## Топ-{top_k} Liquid HNSW конфигураций\n\n")
        if top_configs.empty:
            file.write("Нет успешных Liquid HNSW запусков.\n\n")
        else:
            formatted = top_configs.copy()
            for column in [
                "MSE_Liquid_HNSW",
                "MSE_Classical_ESN",
                "Improvement_Percent",
                "Avalanche_Tau",
                "Covariance_Alpha",
            ]:
                formatted[column] = formatted[column].map(
                    lambda value: f"{value:.6g}" if pd.notna(value) else ""
                )
            file.write(formatted.to_markdown(index=False))
            file.write("\n\n")

        if not failed.empty:
            file.write("## Неуспешные или служебные строки\n\n")
            failed_cols = ["Run_Index", "Status", "Model_Type", "Task", "Error", "Artifacts_Dir"]
            file.write(failed[failed_cols].to_markdown(index=False))
            file.write("\n\n")

    return report_path


def main():
    args = parse_args()
    csv_path = args.csv or get_latest_csv()
    output_dir = Path(args.output_dir or f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Чтение CSV: {csv_path}")
    df = load_results(csv_path)

    plots = {
        "Сравнение MSE": create_mse_chart(df, output_dir),
        "Улучшение относительно ESN": create_improvement_chart(df, output_dir),
        "Критичность и ошибка": create_criticality_chart(df, output_dir),
    }
    paired_comparison, paired_csv_path = save_paired_comparison(df, output_dir)
    report_path = write_markdown_report(
        df,
        csv_path,
        output_dir,
        plots,
        args.top_k,
        paired_comparison,
        paired_csv_path,
    )

    print(f"Отчет сохранен: {report_path}")
    print(f"Папка с материалами: {output_dir}")


if __name__ == "__main__":
    main()
