"""
NutriSmart AI - Core Nutrition & Multi-Feature KNN Recommendation Engine
Menyediakan perhitungan BMR/TDEE (Harris-Benedict), BMI, target makronutrien
dinamis, filter alergi/halal berbasis kata kunci, serta mesin rekomendasi
Multi-Feature Weighted KNN (Calories, Protein, Carbs, Fat) dengan StandardScaler.
"""

import os
import pickle
import re
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FEATURE_COLS = ["calories", "protein_g", "carbs_g", "fat_g"]
FEATURE_WEIGHTS = np.array([1.5, 1.2, 1.0, 1.0], dtype=float)

# Proporsi kalori harian berdasarkan waktu makan (lebih fisiologis daripada dibagi 1/3 rata)
MEAL_SLOTS = [
    {"key": "pagi", "label": "Menu Pagi (Sarapan)", "meal_type": "breakfast", "ratio": 0.25},
    {"key": "siang", "label": "Menu Siang", "meal_type": "main_meal", "ratio": 0.40},
    {"key": "malam", "label": "Menu Malam", "meal_type": "main_meal", "ratio": 0.35},
]

# Profil penyesuaian kalori & Macro Split berdasarkan tujuan berat badan
GOAL_CONFIGS: Dict[str, Dict] = {
    "Turunkan Berat Badan (Defisit)": {
        "kalori_modifikasi": -500,
        "estimasi_berat_per_hari": -0.065,  # ~ -500 kkal / 7700 kkal per kg
        "macro_ratio": {"protein": 0.35, "carbs": 0.40, "fat": 0.25},
        "deskripsi": "Defisit 500 kkal/hari dengan protein lebih tinggi (35%) untuk menjaga massa otot.",
    },
    "Pertahankan Berat (Normal)": {
        "kalori_modifikasi": 0,
        "estimasi_berat_per_hari": 0.0,
        "macro_ratio": {"protein": 0.30, "carbs": 0.50, "fat": 0.20},
        "deskripsi": "Kalori seimbang sesuai TDEE dengan distribusi makronutrien standar (30/50/20).",
    },
    "Naikkan Massa Otot (Surplus)": {
        "kalori_modifikasi": 300,
        "estimasi_berat_per_hari": 0.039,  # ~ +300 kkal / 7700 kkal per kg
        "macro_ratio": {"protein": 0.32, "carbs": 0.48, "fat": 0.20},
        "deskripsi": "Surplus terkontrol +300 kkal/hari untuk mendukung hipertrofi otot optimal.",
    },
}

# Pemetaan alergi/pantangan ke kata kunci turunan bahan makanan
ALLERGY_KEYWORDS: Dict[str, List[str]] = {
    "peanut": ["peanut", "groundnut"],
    "milk": [
        "milk", "cheese", "butter", "cream", "yogurt", "whey",
        "parmesan", "cheddar", "mozzarella", "ricotta", "feta", "dairy",
    ],
    "egg": ["egg", "mayonnaise", "mayo"],
    "seafood": [
        "seafood", "fish", "shrimp", "prawn", "salmon", "tuna", "crab",
        "lobster", "cod", "tilapia", "anchovy", "clam", "oyster",
        "mussel", "squid", "scallop", "halibut", "trout", "sardine", "mackerel",
    ],
    "beef": ["beef", "steak", "veal", "brisket", "sirloin", "ribeye"],
    "pork": [
        "pork", "bacon", "ham", "prosciutto", "pancetta", "lard",
        "pepperoni", "salami", "chorizo", "sausage",
    ],
    "gluten": ["wheat", "flour", "bread", "pasta", "noodle", "barley", "rye", "couscous", "tortilla"],
}

NON_HALAL_KEYWORDS = [
    "pork", "bacon", "ham", "prosciutto", "pancetta", "lard",
    "pepperoni", "salami", "wine", "beer", "rum", "vodka",
    "whiskey", "brandy", "bourbon", "sherry", "mirin", "sake", "liqueur", "alcohol",
]


def hitung_bmr(berat: float, tinggi: float, umur: int, gender: str) -> float:
    """Menghitung Basal Metabolic Rate (BMR) menggunakan rumus Revised Harris-Benedict."""
    if gender.lower() == "pria":
        return 88.362 + (13.397 * berat) + (4.799 * tinggi) - (5.677 * umur)
    return 447.593 + (9.247 * berat) + (3.098 * tinggi) - (4.330 * umur)


def hitung_tdee(berat: float, tinggi: float, umur: int, gender: str, aktivitas: float) -> float:
    """Menghitung Total Daily Energy Expenditure (TDEE)."""
    return hitung_bmr(berat, tinggi, umur, gender) * aktivitas


def hitung_bmi(berat: float, tinggi_cm: float) -> Tuple[float, str]:
    """Menghitung Body Mass Index (BMI) beserta kategori status gizinya."""
    tinggi_m = tinggi_cm / 100.0
    bmi = berat / (tinggi_m ** 2)
    if bmi < 18.5:
        kategori = "Kurus (Underweight)"
    elif bmi < 25.0:
        kategori = "Normal (Ideal)"
    elif bmi < 30.0:
        kategori = "Gemuk (Overweight)"
    else:
        kategori = "Obesitas"
    return bmi, kategori


def hitung_target_makro(target_kalori: float, macro_ratio: Dict[str, float]) -> Dict[str, float]:
    """Mengonversi target kalori dan rasio makro menjadi target gram Protein, Karbohidrat, Lemak."""
    return {
        "calories": float(target_kalori),
        "protein_g": (target_kalori * macro_ratio["protein"]) / 4.0,
        "carbs_g": (target_kalori * macro_ratio["carbs"]) / 4.0,
        "fat_g": (target_kalori * macro_ratio["fat"]) / 9.0,
    }


def _build_keyword_pattern(keywords: List[str]) -> str:
    escaped = [re.escape(k.strip()) for k in keywords if k.strip()]
    return "|".join(escaped)


def filter_alergi(df: pd.DataFrame, list_alergi: List[str], halal_only: bool = False) -> pd.DataFrame:
    """Menyaring resep yang mengandung bahan alergi atau bahan non-halal."""
    keywords: List[str] = []
    for item in list_alergi or []:
        key = item.lower().strip()
        if key in ALLERGY_KEYWORDS:
            keywords.extend(ALLERGY_KEYWORDS[key])
        else:
            keywords.append(key)

    if halal_only:
        keywords.extend(NON_HALAL_KEYWORDS)

    if not keywords:
        return df

    pattern = _build_keyword_pattern(list(set(keywords)))
    mask_bahan = df["ingredients"].str.contains(pattern, case=False, na=False, regex=True)
    mask_nama = df["name"].str.contains(pattern, case=False, na=False, regex=True)
    return df[~(mask_bahan | mask_nama)]


def hitung_skor_kecocokan_multi(target_makro: Dict[str, float], baris_resep: pd.Series) -> float:
    """
    Menghitung skor kecocokan multi-nutrisi (0-100%) berdasarkan kedekatan relatif
    kalori (40%), protein (25%), karbohidrat (20%), dan lemak (15%).
    """
    bobot = {
        "calories": 0.40,
        "protein_g": 0.25,
        "carbs_g": 0.20,
        "fat_g": 0.15,
    }
    total_penalti = 0.0
    for col, w in bobot.items():
        target_val = max(float(target_makro[col]), 1.0)
        actual_val = float(baris_resep[col])
        rel_err = min(1.0, abs(actual_val - target_val) / target_val)
        total_penalti += w * rel_err

    skor = (1.0 - total_penalti) * 100.0
    return float(max(0.0, min(100.0, skor)))


def hitung_skor_kecocokan_kalori(kalori_target: float, kalori_menu: float) -> float:
    """Menghitung skor kecocokan khusus kalori (0-100%)."""
    selisih = abs(kalori_target - kalori_menu)
    skor = 100.0 - ((selisih / max(kalori_target, 1.0)) * 100.0)
    return float(max(0.0, min(100.0, skor)))


def train_and_save_model(
    df: pd.DataFrame,
    model_path: str = "models/knn_model.pkl",
    n_neighbors_pool: int = 500,
) -> Dict:
    """
    Melatih pipeline Multi-Feature Weighted KNN (StandardScaler + NearestNeighbors)
    untuk kategori breakfast, main_meal, dan global, lalu menyimpannya ke file .pkl.
    """
    bundle: Dict = {
        "version": "2.0-multifeature",
        "sklearn_version": sklearn.__version__,
        "feature_cols": FEATURE_COLS,
        "feature_weights": FEATURE_WEIGHTS,
        "n_samples": len(df),
        "pools": {},
    }

    pool_definitions = {
        "breakfast": df.index[df["meal_type"] == "breakfast"].to_numpy(),
        "main_meal": df.index[df["meal_type"] == "main_meal"].to_numpy(),
        "global": df.index.to_numpy(),
    }

    for pool_name, idx_arr in pool_definitions.items():
        if len(idx_arr) == 0:
            continue
        X_raw = df.loc[idx_arr, FEATURE_COLS].to_numpy(dtype=float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw) * FEATURE_WEIGHTS

        k = min(n_neighbors_pool, len(idx_arr))
        knn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto")
        knn.fit(X_scaled)

        bundle["pools"][pool_name] = {
            "scaler": scaler,
            "knn": knn,
            "df_indices": idx_arr,
        }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    return bundle


def load_knn_bundle(model_path: str = "models/knn_model.pkl") -> Dict:
    """Memuat bundle model KNN multi-fitur."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def _query_single_meal(
    df: pd.DataFrame,
    safe_index_set: set,
    model_bundle: Optional[Dict],
    pool_name: str,
    target_makro: Dict[str, float],
    variasi_idx: int,
    exclude_ids: set,
) -> Optional[pd.Series]:
    """Mencari 1 rekomendasi menu optimal untuk satu slot waktu makan menggunakan KNN multi-fitur."""
    query_vec = np.array([[target_makro[c] for c in FEATURE_COLS]], dtype=float)
    weights = model_bundle["feature_weights"] if model_bundle else FEATURE_WEIGHTS

    kandidat_indices: List[int] = []

    # 1. Gunakan model pre-trained dari knn_model.pkl jika tersedia
    if model_bundle and pool_name in model_bundle.get("pools", {}):
        pool = model_bundle["pools"][pool_name]
        scaler = pool["scaler"]
        knn = pool["knn"]
        pool_df_indices = pool["df_indices"]

        query_scaled = scaler.transform(query_vec) * weights
        _, neighbor_pos = knn.kneighbors(query_scaled)

        for pos in neighbor_pos[0]:
            df_idx = int(pool_df_indices[pos])
            if df_idx in safe_index_set and df.at[df_idx, "id"] not in exclude_ids:
                kandidat_indices.append(df_idx)
                if len(kandidat_indices) > variasi_idx:
                    break

    # 2. Fallback jika filter alergi sangat ketat sehingga kandidat dari top-500 tidak cukup
    if len(kandidat_indices) <= variasi_idx:
        if pool_name in ("breakfast", "main_meal"):
            sub_df = df[(df.index.isin(safe_index_set)) & (df["meal_type"] == pool_name)]
            if len(sub_df) <= variasi_idx:
                sub_df = df[df.index.isin(safe_index_set)]
        else:
            sub_df = df[df.index.isin(safe_index_set)]

        sub_df = sub_df[~sub_df["id"].isin(exclude_ids)]
        if len(sub_df) == 0:
            return None

        scaler_fb = StandardScaler()
        X_sub = scaler_fb.fit_transform(sub_df[FEATURE_COLS].to_numpy(dtype=float)) * weights
        q_sub = scaler_fb.transform(query_vec) * weights

        k_fb = min(variasi_idx + 1, len(sub_df))
        knn_fb = NearestNeighbors(n_neighbors=k_fb, metric="euclidean", algorithm="auto")
        knn_fb.fit(X_sub)
        _, pos_fb = knn_fb.kneighbors(q_sub)
        picked_pos = min(variasi_idx, len(pos_fb[0]) - 1)
        return sub_df.iloc[pos_fb[0][picked_pos]]

    return df.loc[kandidat_indices[variasi_idx]]


def rekomendasi_menu_harian(
    df: pd.DataFrame,
    tdee_final: float,
    macro_ratio: Dict[str, float],
    list_alergi: Optional[List[str]] = None,
    halal_only: bool = False,
    variasi_menu: int = 1,
    model_bundle: Optional[Dict] = None,
) -> Tuple[List[Dict], int]:
    """
    Menghasilkan rencana menu lengkap 3 waktu makan (Pagi 25%, Siang 40%, Malam 35%)
    menggunakan Multi-Feature Weighted KNN. Mengembalikan (list_hasil, jumlah_resep_aman).
    """
    df_aman = filter_alergi(df, list_alergi or [], halal_only=halal_only)
    safe_index_set = set(df_aman.index.tolist())
    if len(safe_index_set) < 3:
        return [], len(safe_index_set)

    variasi_idx = max(0, int(variasi_menu) - 1)
    exclude_ids = set()
    hasil: List[Dict] = []

    for slot in MEAL_SLOTS:
        target_kcal_slot = tdee_final * slot["ratio"]
        target_makro_slot = hitung_target_makro(target_kcal_slot, macro_ratio)

        resep = _query_single_meal(
            df=df,
            safe_index_set=safe_index_set,
            model_bundle=model_bundle,
            pool_name=slot["meal_type"],
            target_makro=target_makro_slot,
            variasi_idx=variasi_idx,
            exclude_ids=exclude_ids,
        )
        if resep is None:
            continue

        exclude_ids.add(resep["id"])
        skor_multi = hitung_skor_kecocokan_multi(target_makro_slot, resep)
        skor_kalori = hitung_skor_kecocokan_kalori(target_kcal_slot, float(resep["calories"]))

        hasil.append(
            {
                "slot": slot,
                "target_makro": target_makro_slot,
                "resep": resep,
                "skor_multi": skor_multi,
                "skor_kalori": skor_kalori,
            }
        )

    return hasil, len(safe_index_set)


def rekomendasi_baseline_1fitur(
    df_aman: pd.DataFrame,
    tdee_final: float,
    macro_ratio: Dict[str, float],
) -> List[Dict]:
    """
    Model Baseline (Semester 3): KNN 1-Fitur menggunakan kolom `calories` saja
    dengan pembagian kalori rata 1/3 tanpa StandardScaler dan tanpa pemisahan meal_type.
    Digunakan sebagai pembanding kuantitatif pada skrip evaluasi.
    """
    target_per_makan = tdee_final / 3.0
    knn = NearestNeighbors(n_neighbors=3, metric="euclidean", algorithm="auto")
    knn.fit(df_aman[["calories"]].to_numpy(dtype=float))
    _, indices = knn.kneighbors([[target_per_makan]])

    hasil: List[Dict] = []
    for i, slot in enumerate(MEAL_SLOTS):
        resep = df_aman.iloc[indices[0][i]]
        target_makro_slot = hitung_target_makro(tdee_final * slot["ratio"], macro_ratio)
        hasil.append(
            {
                "slot": slot,
                "target_makro": target_makro_slot,
                "resep": resep,
                "skor_multi": hitung_skor_kecocokan_multi(target_makro_slot, resep),
                "skor_kalori": hitung_skor_kecocokan_kalori(tdee_final * slot["ratio"], float(resep["calories"])),
            }
        )
    return hasil


if __name__ == "__main__":
    data_path = "data/nutrismart_recipes.csv"
    print(f"Memuat dataset: {data_path}")
    df_recipes = pd.read_csv(data_path)

    print("Melatih dan menyimpan model Multi-Feature Weighted KNN...")
    bundle = train_and_save_model(df_recipes, "models/knn_model.pkl")
    print(
        f"Model tersimpan di models/knn_model.pkl "
        f"(sklearn {bundle['sklearn_version']}, {bundle['n_samples']:,} sampel)."
    )

    # Uji simulasi cepat
    tdee = hitung_tdee(berat=70, tinggi=170, umur=22, gender="Pria", aktivitas=1.55)
    goal_cfg = GOAL_CONFIGS["Turunkan Berat Badan (Defisit)"]
    tdee_final = tdee + goal_cfg["kalori_modifikasi"]

    rencana, n_safe = rekomendasi_menu_harian(
        df=df_recipes,
        tdee_final=tdee_final,
        macro_ratio=goal_cfg["macro_ratio"],
        list_alergi=["peanut"],
        halal_only=True,
        variasi_menu=1,
        model_bundle=bundle,
    )
    print(f"\nSimulasi Defisit | Target Harian: {tdee_final:.0f} kkal | Resep Aman: {n_safe:,}")
    for item in rencana:
        r = item["resep"]
        t = item["target_makro"]
        print(
            f"- {item['slot']['label']}: {str(r['name']).title()} | "
            f"{r['calories']:.0f}/{t['calories']:.0f} kkal | "
            f"P:{r['protein_g']:.1f}/{t['protein_g']:.1f}g "
            f"C:{r['carbs_g']:.1f}/{t['carbs_g']:.1f}g "
            f"F:{r['fat_g']:.1f}/{t['fat_g']:.1f}g | "
            f"Match: {item['skor_multi']:.1f}%"
        )
