"""
NutriSmart AI - Data Preprocessing & Nutrition Conversion Pipeline
Memproses dataset resep Food.com (RAW_recipes.csv / cleaned_recipes.csv),
mengonversi kolom nutrisi % Daily Value (PDV) ke satuan gram berdasarkan standar
FDA 2000-kcal Reference Daily Values, menyaring outlier & non-meal items, serta
mengkategorikan waktu makan (breakfast vs main_meal).
"""

import ast
import os
import re
import numpy as np
import pandas as pd

# Standar FDA 2000-kcal Daily Reference Values (sesuai skema PDV Food.com)
FDA_DV_FAT_G = 65.0        # 100% PDV total_fat = 65 g
FDA_DV_PROTEIN_G = 50.0    # 100% PDV protein = 50 g
FDA_DV_CARBS_G = 300.0     # 100% PDV carbohydrates = 300 g
FDA_DV_SUGAR_G = 50.0      # 100% PDV sugar = 50 g
FDA_DV_SODIUM_MG = 2400.0  # 100% PDV sodium = 2400 mg

EXCLUDE_TAGS_PATTERN = (
    r"condiments-etc|beverages|desserts|cocktails|candy|"
    r"cookies-and-brownies|cakes|pies-and-tarts|ice-cream|"
    r"smoothies|shakes|punch|frostings-icings|sauces|marinades-and-rubs|"
    r"jams-and-preserves|bar-cookies|brownies|cupcakes|fudge|dips|spreads|appetizers"
)
BREAKFAST_TAGS_PATTERN = r"\b(?:breakfast|breakfast-eggs|breakfast-casseroles|pancakes-and-waffles|oatmeal)\b"
MAIN_MEAL_TAGS_PATTERN = r"\b(?:main-dish|lunch|dinner|salads|soups-stews|sandwiches|pasta|rice|poultry|meat|seafood|one-dish-meal)\b"


def parse_nutrition_column(df: pd.DataFrame) -> pd.DataFrame:
    """Memecah kolom string list `nutrition` menjadi 7 kolom numerik."""
    nutrition_cols = [
        "calories",
        "total_fat",
        "sugar",
        "sodium",
        "protein",
        "saturated_fat",
        "carbohydrates",
    ]
    if all(col in df.columns for col in nutrition_cols):
        return df

    parsed = df["nutrition"].apply(ast.literal_eval)
    nutrition_df = pd.DataFrame(parsed.tolist(), columns=nutrition_cols, index=df.index)
    return pd.concat([df, nutrition_df], axis=1)


def clean_ingredients_text(value) -> str:
    """Merapikan kolom ingredients dari string list menjadi teks dipisahkan koma."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            items = ast.literal_eval(value)
            if isinstance(items, list):
                return ", ".join(str(item).strip() for item in items if str(item).strip())
        except (ValueError, SyntaxError):
            pass
    return str(value).strip()


def clean_recipe_name(name: str) -> str:
    """Merapikan spasi ganda pada nama resep."""
    return re.sub(r"\s+", " ", str(name)).strip()


def convert_pdv_to_grams(df: pd.DataFrame) -> pd.DataFrame:
    """Mengonversi kolom PDV (% Daily Value) menjadi estimasi gram & persentase makro."""
    df = df.copy()
    df["fat_g"] = (df["total_fat"] * (FDA_DV_FAT_G / 100.0)).round(1)
    df["protein_g"] = (df["protein"] * (FDA_DV_PROTEIN_G / 100.0)).round(1)
    df["carbs_g"] = (df["carbohydrates"] * (FDA_DV_CARBS_G / 100.0)).round(1)
    df["sugar_g"] = (df["sugar"] * (FDA_DV_SUGAR_G / 100.0)).round(1)
    df["sodium_mg"] = (df["sodium"] * (FDA_DV_SODIUM_MG / 100.0)).round(1)

    # Estimasi energi Atwater (4 kkal/g protein, 4 kkal/g karbo, 9 kkal/g lemak)
    atwater_kcal = (4.0 * df["protein_g"]) + (4.0 * df["carbs_g"]) + (9.0 * df["fat_g"])
    df["atwater_kcal"] = atwater_kcal.round(1)

    safe_kcal = atwater_kcal.replace(0, np.nan)
    df["protein_pct"] = ((4.0 * df["protein_g"] / safe_kcal) * 100.0).fillna(0).round(1)
    df["carbs_pct"] = ((4.0 * df["carbs_g"] / safe_kcal) * 100.0).fillna(0).round(1)
    df["fat_pct"] = ((9.0 * df["fat_g"] / safe_kcal) * 100.0).fillna(0).round(1)
    return df


def assign_meal_type(tags_series: pd.Series) -> pd.Series:
    """Mengkategorikan resep ke 'breakfast', 'main_meal', atau 'other' berdasarkan tags."""
    tags_lower = tags_series.fillna("").str.lower()
    is_breakfast = tags_lower.str.contains(BREAKFAST_TAGS_PATTERN, regex=True)
    is_main = tags_lower.str.contains(MAIN_MEAL_TAGS_PATTERN, regex=True)

    return np.where(is_breakfast, "breakfast", np.where(is_main, "main_meal", "other"))


def build_nutrismart_dataset(
    source_path: str = "data/cleaned_recipes.csv",
    fallback_raw_path: str = "data/RAW_recipes.csv",
    output_path: str = "data/nutrismart_recipes.csv",
    max_breakfast: int = 2500,
    max_main_meal: int = 7500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Menjalankan seluruh pipeline preprocessing dan menyimpan dataset siap pakai."""
    if os.path.exists(source_path):
        print(f"Memuat sumber data: {source_path}")
        df = pd.read_csv(source_path)
    elif os.path.exists(fallback_raw_path):
        print(f"Memuat data mentah: {fallback_raw_path}")
        df = pd.read_csv(fallback_raw_path)
    else:
        raise FileNotFoundError("Dataset sumber (cleaned_recipes.csv / RAW_recipes.csv) tidak ditemukan.")

    total_awal = len(df)
    print(f"Jumlah baris awal: {total_awal:,}")

    df = parse_nutrition_column(df)

    # 1. Hapus data kosong pada kolom penting
    required_cols = [
        "name",
        "minutes",
        "tags",
        "steps",
        "ingredients",
        "calories",
        "total_fat",
        "protein",
        "carbohydrates",
    ]
    df = df.dropna(subset=required_cols).copy()
    df["name"] = df["name"].apply(clean_recipe_name)
    df["ingredients"] = df["ingredients"].apply(clean_ingredients_text)
    df = df[df["name"].str.len() >= 3]

    # 2. Hapus duplikat nama resep
    df = df.drop_duplicates(subset=["name"], keep="first")

    # 3. Konversi PDV ke gram
    df = convert_pdv_to_grams(df)

    # 4. Saring non-meal items (saus, bumbu, minuman, dessert murni)
    mask_excluded = df["tags"].str.lower().str.contains(EXCLUDE_TAGS_PATTERN, regex=True, na=False)
    df = df[~mask_excluded]

    # 5. Saring rentang porsi makan realistis & konsistensi Atwater
    atwater_rel_err = (df["calories"] - df["atwater_kcal"]).abs() / df["calories"].replace(0, np.nan)
    mask_valid = (
        (df["calories"] >= 150)
        & (df["calories"] <= 1100)
        & (df["minutes"] >= 5)
        & (df["minutes"] <= 120)
        & (df["n_ingredients"] >= 3)
        & (df["n_steps"] >= 2)
        & (df["protein_g"] >= 3.0)
        & (atwater_rel_err <= 0.30)
    )
    df = df[mask_valid].copy()

    # 6. Kategorikan waktu makan
    df["meal_type"] = assign_meal_type(df["tags"])
    df = df[df["meal_type"].isin(["breakfast", "main_meal"])].copy()

    df_breakfast = df[df["meal_type"] == "breakfast"]
    df_main = df[df["meal_type"] == "main_meal"]
    print(f"Kandidat valid -> Breakfast: {len(df_breakfast):,} | Main Meal: {len(df_main):,}")

    # 7. Sampling seimbang agar ringan di aplikasi namun tetap kaya variasi
    if len(df_breakfast) > max_breakfast:
        df_breakfast = df_breakfast.sample(n=max_breakfast, random_state=random_state)
    if len(df_main) > max_main_meal:
        df_main = df_main.sample(n=max_main_meal, random_state=random_state)

    df_final = (
        pd.concat([df_breakfast, df_main], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    keep_cols = [
        "id",
        "name",
        "meal_type",
        "minutes",
        "n_steps",
        "n_ingredients",
        "calories",
        "protein_g",
        "carbs_g",
        "fat_g",
        "sugar_g",
        "sodium_mg",
        "protein_pct",
        "carbs_pct",
        "fat_pct",
        "total_fat",
        "sugar",
        "sodium",
        "protein",
        "saturated_fat",
        "carbohydrates",
        "tags",
        "ingredients",
        "steps",
    ]
    df_final = df_final[keep_cols]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path, index=False)

    print(
        f"Selesai! Dataset tersimpan di {output_path} "
        f"({len(df_final):,} resep: "
        f"{(df_final['meal_type'] == 'breakfast').sum():,} breakfast, "
        f"{(df_final['meal_type'] == 'main_meal').sum():,} main_meal)."
    )
    return df_final


if __name__ == "__main__":
    build_nutrismart_dataset()
