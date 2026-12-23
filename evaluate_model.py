"""
NutriSmart AI - Quantitative Evaluation & Benchmark Script
Membandingkan performa Baseline KNN 1-Fitur (Calories only) melawan
Upgraded Multi-Feature Weighted KNN (4-Fitur + StandardScaler + Meal-Type Pool)
pada 12 skenario profil pengguna yang beragam.

Output:
- results/evaluation_summary.json
- results/scenario_results.csv
- results/chart_model_comparison.png
- results/chart_dataset_distribution.png
"""

import json
import os
import tempfile
import time

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "nutrismart_mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai_logic import (
    GOAL_CONFIGS,
    filter_alergi,
    hitung_tdee,
    load_knn_bundle,
    rekomendasi_baseline_1fitur,
    rekomendasi_menu_harian,
)

SCENARIOS = [
    {"id": "S01", "nama": "Mahasiswa Pria - Defisit", "gender": "Pria", "umur": 21, "berat": 78, "tinggi": 172, "aktivitas": 1.375, "goal": "Turunkan Berat Badan (Defisit)", "alergi": [], "halal": True},
    {"id": "S02", "nama": "Mahasiswi - Defisit (Alergi Kacang)", "gender": "Wanita", "umur": 20, "berat": 64, "tinggi": 158, "aktivitas": 1.375, "goal": "Turunkan Berat Badan (Defisit)", "alergi": ["peanut"], "halal": True},
    {"id": "S03", "nama": "Pekerja Pria - Normal", "gender": "Pria", "umur": 28, "berat": 70, "tinggi": 174, "aktivitas": 1.55, "goal": "Pertahankan Berat (Normal)", "alergi": [], "halal": True},
    {"id": "S04", "nama": "Pekerja Wanita - Normal (Alergi Susu)", "gender": "Wanita", "umur": 26, "berat": 55, "tinggi": 162, "aktivitas": 1.55, "goal": "Pertahankan Berat (Normal)", "alergi": ["milk"], "halal": True},
    {"id": "S05", "nama": "Atlet Pria - Surplus", "gender": "Pria", "umur": 23, "berat": 68, "tinggi": 176, "aktivitas": 1.725, "goal": "Naikkan Massa Otot (Surplus)", "alergi": [], "halal": True},
    {"id": "S06", "nama": "Atlet Wanita - Surplus (Alergi Seafood)", "gender": "Wanita", "umur": 24, "berat": 54, "tinggi": 165, "aktivitas": 1.725, "goal": "Naikkan Massa Otot (Surplus)", "alergi": ["seafood"], "halal": True},
    {"id": "S07", "nama": "Dewasa Pria Sedentari - Defisit", "gender": "Pria", "umur": 38, "berat": 88, "tinggi": 170, "aktivitas": 1.2, "goal": "Turunkan Berat Badan (Defisit)", "alergi": ["beef"], "halal": True},
    {"id": "S08", "nama": "Dewasa Wanita Sedentari - Defisit", "gender": "Wanita", "umur": 35, "berat": 68, "tinggi": 156, "aktivitas": 1.2, "goal": "Turunkan Berat Badan (Defisit)", "alergi": ["egg"], "halal": True},
    {"id": "S09", "nama": "Pria Aktif - Normal (Bebas Gluten)", "gender": "Pria", "umur": 30, "berat": 74, "tinggi": 178, "aktivitas": 1.55, "goal": "Pertahankan Berat (Normal)", "alergi": ["gluten"], "halal": True},
    {"id": "S10", "nama": "Wanita Aktif - Normal (Multi Alergi)", "gender": "Wanita", "umur": 29, "berat": 58, "tinggi": 163, "aktivitas": 1.55, "goal": "Pertahankan Berat (Normal)", "alergi": ["peanut", "seafood"], "halal": True},
    {"id": "S11", "nama": "Pria Bulking - Surplus (Alergi Susu)", "gender": "Pria", "umur": 22, "berat": 62, "tinggi": 173, "aktivitas": 1.55, "goal": "Naikkan Massa Otot (Surplus)", "alergi": ["milk"], "halal": False},
    {"id": "S12", "nama": "Lansia Awal - Normal (Alergi Telur)", "gender": "Pria", "umur": 52, "berat": 72, "tinggi": 168, "aktivitas": 1.375, "goal": "Pertahankan Berat (Normal)", "alergi": ["egg"], "halal": True},
]


def _extract_metrics(plan_items):
    err_cal, err_p, err_c, err_f, scores = [], [], [], [], []
    for item in plan_items:
        t = item["target_makro"]
        r = item["resep"]
        err_cal.append(abs(float(r["calories"]) - float(t["calories"])))
        err_p.append(abs(float(r["protein_g"]) - float(t["protein_g"])))
        err_c.append(abs(float(r["carbs_g"]) - float(t["carbs_g"])))
        err_f.append(abs(float(r["fat_g"]) - float(t["fat_g"])))
        scores.append(float(item["skor_multi"]))
    return {
        "mae_calories": float(np.mean(err_cal)),
        "mae_protein_g": float(np.mean(err_p)),
        "mae_carbs_g": float(np.mean(err_c)),
        "mae_fat_g": float(np.mean(err_f)),
        "avg_multi_match_pct": float(np.mean(scores)),
    }


def run_benchmark():
    df = pd.read_csv("data/nutrismart_recipes.csv")
    bundle = load_knn_bundle("models/knn_model.pkl")

    os.makedirs("results", exist_ok=True)

    rows = []
    base_agg = {"mae_calories": [], "mae_protein_g": [], "mae_carbs_g": [], "mae_fat_g": [], "avg_multi_match_pct": [], "latency_ms": []}
    upg_agg = {"mae_calories": [], "mae_protein_g": [], "mae_carbs_g": [], "mae_fat_g": [], "avg_multi_match_pct": [], "latency_ms": []}

    for sc in SCENARIOS:
        goal_cfg = GOAL_CONFIGS[sc["goal"]]
        tdee_dasar = hitung_tdee(sc["berat"], sc["tinggi"], sc["umur"], sc["gender"], sc["aktivitas"])
        tdee_final = max(1200.0, tdee_dasar + goal_cfg["kalori_modifikasi"])
        macro_ratio = goal_cfg["macro_ratio"]

        df_aman = filter_alergi(df, sc["alergi"], halal_only=sc["halal"])

        # 1. Baseline 1D KNN
        t0 = time.perf_counter()
        base_plan = rekomendasi_baseline_1fitur(df_aman, tdee_final, macro_ratio)
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_m = _extract_metrics(base_plan)

        # 2. Upgraded Multi-Feature 4D Weighted KNN
        t1 = time.perf_counter()
        upg_plan, n_safe = rekomendasi_menu_harian(
            df=df,
            tdee_final=tdee_final,
            macro_ratio=macro_ratio,
            list_alergi=sc["alergi"],
            halal_only=sc["halal"],
            variasi_menu=1,
            model_bundle=bundle,
        )
        upg_ms = (time.perf_counter() - t1) * 1000.0
        upg_m = _extract_metrics(upg_plan)

        for k in ["mae_calories", "mae_protein_g", "mae_carbs_g", "mae_fat_g", "avg_multi_match_pct"]:
            base_agg[k].append(base_m[k])
            upg_agg[k].append(upg_m[k])
        base_agg["latency_ms"].append(base_ms)
        upg_agg["latency_ms"].append(upg_ms)

        rows.append(
            {
                "scenario_id": sc["id"],
                "profil": sc["nama"],
                "target_kkal": round(tdee_final, 1),
                "resep_aman": n_safe,
                "baseline_match_pct": round(base_m["avg_multi_match_pct"], 2),
                "upgraded_match_pct": round(upg_m["avg_multi_match_pct"], 2),
                "baseline_mae_protein_g": round(base_m["mae_protein_g"], 2),
                "upgraded_mae_protein_g": round(upg_m["mae_protein_g"], 2),
                "baseline_mae_carbs_g": round(base_m["mae_carbs_g"], 2),
                "upgraded_mae_carbs_g": round(upg_m["mae_carbs_g"], 2),
                "baseline_mae_fat_g": round(base_m["mae_fat_g"], 2),
                "upgraded_mae_fat_g": round(upg_m["mae_fat_g"], 2),
                "baseline_mae_cal": round(base_m["mae_calories"], 2),
                "upgraded_mae_cal": round(upg_m["mae_calories"], 2),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv("results/scenario_results.csv", index=False)

    summary = {
        "num_scenarios": len(SCENARIOS),
        "dataset_size": int(len(df)),
        "breakfast_count": int((df["meal_type"] == "breakfast").sum()),
        "main_meal_count": int((df["meal_type"] == "main_meal").sum()),
        "baseline_1d": {
            "avg_multi_match_pct": float(np.mean(base_agg["avg_multi_match_pct"])),
            "mae_calories": float(np.mean(base_agg["mae_calories"])),
            "mae_protein_g": float(np.mean(base_agg["mae_protein_g"])),
            "mae_carbs_g": float(np.mean(base_agg["mae_carbs_g"])),
            "mae_fat_g": float(np.mean(base_agg["mae_fat_g"])),
            "avg_latency_ms": float(np.mean(base_agg["latency_ms"])),
        },
        "upgraded_4d": {
            "avg_multi_match_pct": float(np.mean(upg_agg["avg_multi_match_pct"])),
            "mae_calories": float(np.mean(upg_agg["mae_calories"])),
            "mae_protein_g": float(np.mean(upg_agg["mae_protein_g"])),
            "mae_carbs_g": float(np.mean(upg_agg["mae_carbs_g"])),
            "mae_fat_g": float(np.mean(upg_agg["mae_fat_g"])),
            "avg_latency_ms": float(np.mean(upg_agg["latency_ms"])),
        },
    }

    with open("results/evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _generate_comparison_chart(summary)
    _generate_dataset_chart(df)

    print("=== RINGKASAN EVALUASI (12 SKENARIO PROFIL PENGGUNA) ===")
    print(f"Baseline KNN 1D  -> Match: {summary['baseline_1d']['avg_multi_match_pct']:.2f}% | "
          f"MAE Kalori: {summary['baseline_1d']['mae_calories']:.2f} kkal | "
          f"MAE P/C/F: {summary['baseline_1d']['mae_protein_g']:.2f}g / {summary['baseline_1d']['mae_carbs_g']:.2f}g / {summary['baseline_1d']['mae_fat_g']:.2f}g")
    print(f"Upgraded KNN 4D  -> Match: {summary['upgraded_4d']['avg_multi_match_pct']:.2f}% | "
          f"MAE Kalori: {summary['upgraded_4d']['mae_calories']:.2f} kkal | "
          f"MAE P/C/F: {summary['upgraded_4d']['mae_protein_g']:.2f}g / {summary['upgraded_4d']['mae_carbs_g']:.2f}g / {summary['upgraded_4d']['mae_fat_g']:.2f}g")
    print("File output tersimpan di folder results/.")


def _generate_comparison_chart(summary):
    b = summary["baseline_1d"]
    u = summary["upgraded_4d"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: MAE Makronutrien (lebih rendah lebih baik)
    labels = ["Protein (g)", "Karbohidrat (g)", "Lemak (g)"]
    base_vals = [b["mae_protein_g"], b["mae_carbs_g"], b["mae_fat_g"]]
    upg_vals = [u["mae_protein_g"], u["mae_carbs_g"], u["mae_fat_g"]]

    x = np.arange(len(labels))
    width = 0.36
    bars1 = axes[0].bar(x - width / 2, base_vals, width, label="Baseline KNN 1-Fitur", color="#94a3b8", edgecolor="none")
    bars2 = axes[0].bar(x + width / 2, upg_vals, width, label="Upgraded Weighted KNN 4-Fitur", color="#0f766e", edgecolor="none")

    axes[0].set_title("Perbandingan Error Makronutrien (MAE)\n(Lebih Rendah Lebih Baik)", fontsize=11, fontweight="bold", color="#0f172a", pad=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.5, color="#1e293b")
    axes[0].set_ylabel("Mean Absolute Error (gram)", fontsize=9.5, color="#1e293b")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}g", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

    # Panel 2: Skor Kecocokan Multi-Nutrisi & MAE Kalori
    models = ["Baseline KNN\n(1-Fitur)", "Upgraded KNN\n(4-Fitur + Scaler)"]
    match_vals = [b["avg_multi_match_pct"], u["avg_multi_match_pct"]]
    colors = ["#94a3b8", "#0f766e"]
    bars_m = axes[1].bar(models, match_vals, width=0.48, color=colors)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Rata-Rata Skor Kecocokan Multi-Nutrisi\n(Lebih Tinggi Lebih Baik)", fontsize=11, fontweight="bold", color="#0f172a", pad=12)
    axes[1].set_ylabel("Skor Kecocokan (%)", fontsize=9.5, color="#1e293b")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    for bar in bars_m:
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0f172a")

    plt.tight_layout(pad=2.0)
    plt.savefig("results/chart_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _generate_dataset_chart(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Histogram Kalori per Meal Type
    bf = df[df["meal_type"] == "breakfast"]["calories"]
    mm = df[df["meal_type"] == "main_meal"]["calories"]
    axes[0].hist(mm, bins=25, alpha=0.72, label=f"Main Meal (n={len(mm):,})", color="#0f766e")
    axes[0].hist(bf, bins=25, alpha=0.78, label=f"Breakfast (n={len(bf):,})", color="#f59e0b")
    axes[0].set_title("Distribusi Kalori Dataset Terkurasi (10.000 Resep)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    axes[0].set_xlabel("Kalori per Porsi (kkal)", fontsize=9.5)
    axes[0].set_ylabel("Jumlah Resep", fontsize=9.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)

    # Panel 2: Rata-rata Gram Makronutrien per Kategori
    means_bf = [df[df["meal_type"] == "breakfast"][c].mean() for c in ["protein_g", "carbs_g", "fat_g"]]
    means_mm = [df[df["meal_type"] == "main_meal"][c].mean() for c in ["protein_g", "carbs_g", "fat_g"]]
    x = np.arange(3)
    w = 0.35
    b1 = axes[1].bar(x - w / 2, means_bf, w, label="Breakfast", color="#f59e0b")
    b2 = axes[1].bar(x + w / 2, means_mm, w, label="Main Meal", color="#0f766e")
    axes[1].set_title("Rata-Rata Kandungan Makronutrien per Kategori", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Protein (g)", "Karbohidrat (g)", "Lemak (g)"], fontsize=9.5)
    axes[1].set_ylabel("Rata-Rata (gram)", fontsize=9.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}g", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

    plt.tight_layout(pad=2.0)
    plt.savefig("results/chart_dataset_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
