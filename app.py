import ast
import base64
import json
import os
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_logic import (
    ALLERGY_KEYWORDS,
    GOAL_CONFIGS,
    MEAL_SLOTS,
    hitung_bmi,
    hitung_bmr,
    hitung_target_makro,
    hitung_tdee,
    load_knn_bundle,
    rekomendasi_menu_harian,
    train_and_save_model,
)

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="NutriSmart AI | Sistem Rekomendasi Nutrisi Personal",
    page_icon="data/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_img_as_base64(file_path: str) -> str:
    if os.path.exists(file_path):
        with open(file_path, "rb") as img_file:
            return f"data:image/jpeg;base64,{base64.b64encode(img_file.read()).decode()}"
    return "https://via.placeholder.com/600x360?text=NutriSmart+Menu"


@st.cache_data
def load_data() -> pd.DataFrame:
    if os.path.exists("data/nutrismart_recipes.csv"):
        return pd.read_csv("data/nutrismart_recipes.csv")
    raise FileNotFoundError("Dataset data/nutrismart_recipes.csv belum tersedia. Jalankan clean_data.py terlebih dahulu.")


@st.cache_resource
def load_model(_df: pd.DataFrame):
    model_path = "models/knn_model.pkl"
    if os.path.exists(model_path):
        try:
            bundle = load_knn_bundle(model_path)
            if isinstance(bundle, dict) and bundle.get("version") == "2.0-multifeature" and bundle.get("n_samples") == len(_df):
                return bundle
        except Exception:
            pass
    return train_and_save_model(_df, model_path)


# --- 2. INJEKSI CSS MODERN HEALTH-TECH ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    .sidebar-section {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0f766e;
        border-radius: 10px;
        padding: 10px 12px;
        margin: 8px 0 12px 0;
    }
    .sidebar-section-title {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: 0.01em;
    }
    .sidebar-section-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin: 2px 0 0 0;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
        border-radius: 20px;
        padding: 26px 30px;
        color: #ffffff;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #ccfbf1;
        margin: 6px 0 0 0;
        max-width: 720px;
        line-height: 1.5;
    }
    .hero-badges {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #f0fdfa;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        backdrop-filter: blur(6px);
    }

    /* KPI Cards */
    .kpi-metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0f172a;
        margin: 6px 0 6px 0;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
    }
    .status-chip {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
    }
    .chip-green { background: #dcfce7; color: #166534; }
    .chip-teal  { background: #ccfbf1; color: #115e59; }
    .chip-blue  { background: #dbeafe; color: #1e40af; }
    .chip-amber { background: #fef3c7; color: #92400e; }
    .chip-red   { background: #fee2e2; color: #991b1b; }

    /* Panel Chart Container */
    .panel-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
        margin-bottom: 16px;
    }
    .section-heading {
        font-size: 1.12rem;
        font-weight: 800;
        color: #0f172a;
        margin: 18px 0 12px 0;
        letter-spacing: -0.01em;
    }
    .section-caption {
        font-size: 0.86rem;
        color: #64748b;
        margin: -8px 0 14px 0;
    }

    /* Recipe Card */
    .slot-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .slot-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
    }
    .slot-target {
        font-size: 0.76rem;
        font-weight: 600;
        color: #0f766e;
        background: #f0fdfa;
        border: 1px solid #99f6e4;
        padding: 3px 9px;
        border-radius: 999px;
    }
    .recipe-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 10px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .recipe-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.09);
    }
    .recipe-img-wrap {
        position: relative;
        width: 100%;
        height: 155px;
        overflow: hidden;
    }
    .recipe-img {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    .recipe-img-overlay {
        position: absolute;
        inset: 0;
        background: linear-gradient(to top, rgba(15, 23, 42, 0.65) 0%, rgba(15, 23, 42, 0.05) 60%);
    }
    .img-badge-left {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(15, 23, 42, 0.75);
        color: #ffffff;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 4px 9px;
        border-radius: 999px;
    }
    .img-badge-right {
        position: absolute;
        top: 10px;
        right: 10px;
        background: #0f766e;
        color: #ffffff;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
    }
    .recipe-content {
        padding: 16px 18px 18px 18px;
    }
    .recipe-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.35;
        min-height: 2.7em;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 10px;
    }
    .cal-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 10px;
    }
    .cal-main {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0f766e;
    }
    .cal-diff {
        font-size: 0.76rem;
        color: #64748b;
        font-weight: 600;
    }
    .macro-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        margin-bottom: 12px;
    }
    .macro-pill {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 6px 8px;
        text-align: center;
    }
    .macro-pill-label {
        font-size: 0.68rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
    }
    .macro-pill-val {
        font-size: 0.84rem;
        color: #0f172a;
        font-weight: 700;
    }
    .progress-track {
        background: #e2e8f0;
        height: 7px;
        border-radius: 999px;
        overflow: hidden;
    }
    .progress-fill {
        background: linear-gradient(90deg, #0f766e, #14b8a6);
        height: 100%;
        border-radius: 999px;
    }

    /* Expander polish */
    div[data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #0f766e !important;
        color: #ffffff !important;
        border-color: #0f766e !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 3. MUAT DATA & MODEL ---
try:
    df = load_data()
    model_bundle = load_model(df)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


# --- 4. SIDEBAR (PANEL PROFIL & PREFERENSI) ---
if os.path.exists("data/logo.png"):
    st.sidebar.image("data/logo.png", width="stretch")

st.sidebar.markdown(
    """
    <div style="text-align:center; margin-top:-6px; margin-bottom:14px;">
        <span style="background:#f0fdfa; color:#0f766e; border:1px solid #99f6e4; padding:3px 10px; border-radius:999px; font-size:0.74rem; font-weight:700;">
            Multi-Feature Weighted KNN v2.0
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar.form("profile_form"):
    st.markdown(
        """
        <div class="sidebar-section">
            <p class="sidebar-section-title">1. Data Personal & Metabolisme</p>
            <p class="sidebar-section-sub">Digunakan untuk rumus Harris-Benedict & BMI</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_umur, col_gender = st.columns(2)
    with col_umur:
        umur = st.number_input("Umur (thn)", min_value=12, max_value=95, value=22)
    with col_gender:
        gender = st.selectbox("Gender", ["Pria", "Wanita"])

    col_berat, col_tinggi = st.columns(2)
    with col_berat:
        berat = st.number_input("Berat (kg)", min_value=30.0, max_value=180.0, value=68.0, step=0.5)
    with col_tinggi:
        tinggi = st.number_input("Tinggi (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)

    aktivitas_dict = {
        "Sangat Jarang (Sedentari)": 1.2,
        "Jarang (Olahraga 1-3x/mg)": 1.375,
        "Sedang (Olahraga 3-5x/mg)": 1.55,
        "Sering (Olahraga 6-7x/mg)": 1.725,
    }
    aktivitas_label = st.selectbox("Tingkat Aktivitas", list(aktivitas_dict.keys()), index=2)
    aktivitas_val = aktivitas_dict[aktivitas_label]

    st.markdown(
        """
        <div class="sidebar-section" style="border-left-color:#14b8a6; margin-top:14px;">
            <p class="sidebar-section-title">2. Target Tubuh & Filter Gizi</p>
            <p class="sidebar-section-sub">Menyesuaikan kalori, macro split, dan alergi</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    target_tubuh = st.selectbox("Target Berat Badan", list(GOAL_CONFIGS.keys()), index=0)
    variasi_menu = st.slider(
        "Alternatif Rekomendasi Menu",
        min_value=1,
        max_value=5,
        value=1,
        help="Geser untuk melihat alternatif tetangga terdekat berikutnya dari model KNN.",
    )
    alergi_input = st.multiselect(
        "Filter Alergi / Pantangan",
        options=list(ALLERGY_KEYWORDS.keys()),
        default=[],
        help="Menyaring bahan utama beserta seluruh bahan turunannya (mis. milk -> cheese, butter, cream).",
    )
    halal_only = st.checkbox(
        "Mode Halal (Bebas Babi & Alkohol)",
        value=True,
        help="Menyaring resep yang mengandung babi, bacon, ham, wine, mirin, dan alkohol.",
    )

    submitted = st.form_submit_button("Analisis & Rekomendasikan Menu", width="stretch", type="primary")


# --- 5. KALKULASI METABOLISME & INFERENSI AI ---
goal_cfg = GOAL_CONFIGS[target_tubuh]
bmr = hitung_bmr(berat, tinggi, int(umur), gender)
tdee_dasar = hitung_tdee(berat, tinggi, int(umur), gender, aktivitas_val)
kalori_modifikasi = goal_cfg["kalori_modifikasi"]
estimasi_berat_per_hari = goal_cfg["estimasi_berat_per_hari"]
macro_ratio = goal_cfg["macro_ratio"]

# Batas bawah kalori aman harian (minimal 1200 kkal)
tdee_final = max(1200.0, tdee_dasar + kalori_modifikasi)
target_harian_makro = hitung_target_makro(tdee_final, macro_ratio)
bmi, kategori_bmi = hitung_bmi(berat, tinggi)

rencana_menu, jumlah_resep_aman = rekomendasi_menu_harian(
    df=df,
    tdee_final=tdee_final,
    macro_ratio=macro_ratio,
    list_alergi=alergi_input,
    halal_only=halal_only,
    variasi_menu=variasi_menu,
    model_bundle=model_bundle,
)

# Hitung total aktual dari 3 menu rekomendasi
total_kalori_aktual = sum(float(item["resep"]["calories"]) for item in rencana_menu)
total_protein_aktual = sum(float(item["resep"]["protein_g"]) for item in rencana_menu)
total_carbs_aktual = sum(float(item["resep"]["carbs_g"]) for item in rencana_menu)
total_fat_aktual = sum(float(item["resep"]["fat_g"]) for item in rencana_menu)
rata_match = (
    sum(item["skor_multi"] for item in rencana_menu) / len(rencana_menu)
    if rencana_menu
    else 0.0
)

# --- 6. HERO BANNER ---
st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <h1 class="hero-title">NutriSmart AI Dashboard</h1>
            <p class="hero-sub">
                Sistem rekomendasi menu harian personal berbasis <b>Revised Harris-Benedict</b> dan
                <b>Multi-Feature Weighted K-Nearest Neighbors</b> (Kalori, Protein, Karbohidrat, Lemak).
            </p>
        </div>
        <div class="hero-badges">
            <span class="hero-pill">Dataset: {len(df):,} Resep</span>
            <span class="hero-pill">Kandidat Aman: {jumlah_resep_aman:,}</span>
            <span class="hero-pill">Alternatif #{variasi_menu}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 7. BARIS KPI RINGKASAN (4 KARTU) ---
bmi_chip_class = (
    "chip-green"
    if "Normal" in kategori_bmi
    else ("chip-blue" if "Kurus" in kategori_bmi else ("chip-amber" if "Gemuk" in kategori_bmi else "chip-red"))
)
delta_text = (
    f"{kalori_modifikasi:+.0f} kkal dari TDEE"
    if kalori_modifikasi != 0
    else "Seimbang sesuai TDEE"
)
delta_chip = "chip-amber" if kalori_modifikasi < 0 else ("chip-blue" if kalori_modifikasi > 0 else "chip-green")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-metric-card">
            <div class="kpi-label">Target Kalori Harian</div>
            <div class="kpi-value">{tdee_final:,.0f} <span style="font-size:0.95rem; font-weight:600; color:#64748b;">kkal</span></div>
            <span class="status-chip {delta_chip}">{delta_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-metric-card">
            <div class="kpi-label">Indeks Massa Tubuh (BMI)</div>
            <div class="kpi-value">{bmi:.1f}</div>
            <span class="status-chip {bmi_chip_class}">{kategori_bmi}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-metric-card">
            <div class="kpi-label">Metabolisme Basal & TDEE</div>
            <div class="kpi-value">{tdee_dasar:,.0f} <span style="font-size:0.95rem; font-weight:600; color:#64748b;">kkal</span></div>
            <div class="kpi-sub">BMR: <b>{bmr:,.0f} kkal</b> &bull; Faktor: <b>{aktivitas_val}x</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-metric-card">
            <div class="kpi-label">Skor Kecocokan AI</div>
            <div class="kpi-value">{rata_match:.1f}%</div>
            <span class="status-chip chip-teal">Total Menu: {total_kalori_aktual:,.0f} kkal</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- 8. PROFIL METABOLIK & MACRO SPLIT ---
st.markdown("<div class='section-heading'>Profil Metabolik & Target Makronutrien</div>", unsafe_allow_html=True)
st.markdown(f"<div class='section-caption'>{goal_cfg['deskripsi']}</div>", unsafe_allow_html=True)

col_gauge, col_donut = st.columns([1.15, 1.0])

with col_gauge:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(tdee_final),
            delta={"reference": round(tdee_dasar), "increasing": {"color": "#2563eb"}, "decreasing": {"color": "#d97706"}},
            number={"suffix": " kkal", "font": {"size": 34, "color": "#0f172a"}},
            title={"text": "<b>Target Energi Harian</b><br><span style='font-size:12px;color:#64748b'>Pagi 25% | Siang 40% | Malam 35%</span>", "font": {"size": 15, "color": "#0f172a"}},
            gauge={
                "axis": {"range": [0, 4000], "tickwidth": 1, "tickcolor": "#cbd5e1"},
                "bar": {"color": "#0f766e", "thickness": 0.72},
                "bgcolor": "#e2e8f0",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 1500], "color": "#f1f5f9"},
                    {"range": [1500, 2600], "color": "#ecfdf5"},
                    {"range": [2600, 4000], "color": "#f0fdfa"},
                ],
            },
        )
    )
    fig_gauge.update_layout(
        height=275,
        margin=dict(l=24, r=24, t=72, b=10),
        paper_bgcolor="#ffffff",
        font=dict(family="Plus Jakarta Sans", color="#0f172a"),
    )
    with st.container(border=True):
        st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})

with col_donut:
    macro_labels = [
        f"Protein ({int(macro_ratio['protein']*100)}% • {target_harian_makro['protein_g']:.0f}g)",
        f"Karbohidrat ({int(macro_ratio['carbs']*100)}% • {target_harian_makro['carbs_g']:.0f}g)",
        f"Lemak ({int(macro_ratio['fat']*100)}% • {target_harian_makro['fat_g']:.0f}g)",
    ]
    macro_vals = [
        int(macro_ratio["protein"] * 100),
        int(macro_ratio["carbs"] * 100),
        int(macro_ratio["fat"] * 100),
    ]
    fig_donut = go.Figure(
        data=[
            go.Pie(
                labels=macro_labels,
                values=macro_vals,
                hole=0.62,
                marker=dict(colors=["#0f766e", "#14b8a6", "#f59e0b"], line=dict(color="#ffffff", width=3)),
                textinfo="percent",
                textfont=dict(size=13, color="#ffffff"),
            )
        ]
    )
    fig_donut.update_layout(
        title=dict(text="<b>Target Distribusi Makronutrien</b>", x=0.02, y=0.95, font=dict(size=15, color="#0f172a")),
        height=275,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="#ffffff",
        showlegend=True,
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=0.98, font=dict(size=12, color="#334155")),
        font=dict(family="Plus Jakarta Sans", color="#0f172a"),
    )
    with st.container(border=True):
        st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

# --- 9. REKOMENDASI MENU HARIAN (3 KARTU) ---
st.markdown("<div class='section-heading'>Rekomendasi Menu Hari Ini</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='section-caption'>Dipilih secara optimal menggunakan <b>Multi-Feature Weighted KNN</b> berdasarkan kedekatan kalori, protein, karbohidrat, dan lemak pada kategori waktu makan masing-masing.</div>",
    unsafe_allow_html=True,
)

if len(rencana_menu) == 3:
    gambar_slot = [
        get_img_as_base64("data/makananpagi.jpg"),
        get_img_as_base64("data/makanansiang.jpg"),
        get_img_as_base64("data/makananmalam.jpg"),
    ]
    cols_menu = st.columns(3)

    for i, item in enumerate(rencana_menu):
        slot = item["slot"]
        resep = item["resep"]
        t_makro = item["target_makro"]
        skor_multi = item["skor_multi"]

        kalori_menu = float(resep["calories"])
        selisih_kcal = kalori_menu - t_makro["calories"]
        nama_masakan = html.escape(str(resep["name"]).title())
        menit = int(resep["minutes"])

        with cols_menu[i]:
            st.markdown(
                f"""
                <div class="slot-header">
                    <span class="slot-title">{slot['label']}</span>
                    <span class="slot-target">Target {t_makro['calories']:.0f} kkal ({int(slot['ratio']*100)}%)</span>
                </div>
                <div class="recipe-card">
                    <div class="recipe-img-wrap">
                        <img src="{gambar_slot[i]}" class="recipe-img" alt="{nama_masakan}">
                        <div class="recipe-img-overlay"></div>
                        <span class="img-badge-left">{menit} menit</span>
                        <span class="img-badge-right">{skor_multi:.1f}% Match</span>
                    </div>
                    <div class="recipe-content">
                        <div class="recipe-title" title="{nama_masakan}">{nama_masakan}</div>
                        <div class="cal-row">
                            <span class="cal-main">{kalori_menu:.0f} kkal</span>
                            <span class="cal-diff">Selisih {selisih_kcal:+.0f} kkal</span>
                        </div>
                        <div class="macro-grid">
                            <div class="macro-pill">
                                <div class="macro-pill-label">Protein</div>
                                <div class="macro-pill-val">{float(resep['protein_g']):.1f}g</div>
                            </div>
                            <div class="macro-pill">
                                <div class="macro-pill-label">Karbo</div>
                                <div class="macro-pill-val">{float(resep['carbs_g']):.1f}g</div>
                            </div>
                            <div class="macro-pill">
                                <div class="macro-pill-label">Lemak</div>
                                <div class="macro-pill-val">{float(resep['fat_g']):.1f}g</div>
                            </div>
                        </div>
                        <div class="progress-track">
                            <div class="progress-fill" style="width:{skor_multi:.1f}%;"></div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Detail Bahan, Gizi & Cara Masak"):
                st.markdown(
                    f"**Target Slot:** {t_makro['calories']:.0f} kkal "
                    f"(P: {t_makro['protein_g']:.1f}g, C: {t_makro['carbs_g']:.1f}g, F: {t_makro['fat_g']:.1f}g)"
                )
                st.markdown(
                    f"**Nutrisi Tambahan:** Gula {float(resep['sugar_g']):.1f}g &bull; "
                    f"Natrium {float(resep['sodium_mg']):.0f}mg &bull; "
                    f"Waktu Masak {menit} menit"
                )
                st.markdown("**Bahan-bahan:**")
                st.write(str(resep["ingredients"]).capitalize())

                steps_raw = resep.get("steps", "[]")
                steps_list = []
                if isinstance(steps_raw, list):
                    steps_list = steps_raw
                elif isinstance(steps_raw, str) and steps_raw.strip():
                    try:
                        parsed = ast.literal_eval(steps_raw)
                        if isinstance(parsed, list):
                            steps_list = parsed
                    except (ValueError, SyntaxError):
                        steps_list = []

                if steps_list:
                    st.markdown("**Langkah Memasak:**")
                    langkah_rapi = "\n".join(
                        f"{idx}. {str(step).strip().capitalize()}"
                        for idx, step in enumerate(steps_list, start=1)
                        if str(step).strip()
                    )
                    st.write(langkah_rapi)
else:
    st.warning("Jumlah resep yang memenuhi kombinasi filter alergi Anda terlalu sedikit. Silakan kurangi sebagian filter pantangan.")

# --- 10. ANALISIS LANJUTAN & TRANSPARANSI AI (TABS) ---
st.markdown("<div class='section-heading'>Analisis Nutrisi & Evaluasi Sistem AI</div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(
    [
        "Kecocokan Target vs Aktual",
        "Proyeksi Berat Badan 30 Hari",
        "Benchmark Model AI (Baseline vs Upgrade)",
    ]
)

with tab1:
    nutrients = ["Protein (g)", "Karbohidrat (g)", "Lemak (g)"]
    target_vals = [
        round(target_harian_makro["protein_g"], 1),
        round(target_harian_makro["carbs_g"], 1),
        round(target_harian_makro["fat_g"], 1),
    ]
    actual_vals = [
        round(total_protein_aktual, 1),
        round(total_carbs_aktual, 1),
        round(total_fat_aktual, 1),
    ]

    fig_bar = go.Figure()
    fig_bar.add_trace(
        go.Bar(
            name="Target Harian",
            x=nutrients,
            y=target_vals,
            marker_color="#cbd5e1",
            text=[f"{v}g" for v in target_vals],
            textposition="outside",
        )
    )
    fig_bar.add_trace(
        go.Bar(
            name="Total Rekomendasi AI (3 Menu)",
            x=nutrients,
            y=actual_vals,
            marker_color="#0f766e",
            text=[f"{v}g" for v in actual_vals],
            textposition="outside",
        )
    )
    fig_bar.update_layout(
        barmode="group",
        height=310,
        margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Plus Jakarta Sans", color="#0f172a"),
        yaxis=dict(title="Jumlah (gram)", showgrid=True, gridcolor="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    with st.container(border=True):
        st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

with tab2:
    hari = list(range(1, 32))
    proyeksi_berat = [round(berat + (d * estimasi_berat_per_hari), 2) for d in hari]
    berat_akhir = proyeksi_berat[-1]
    selisih_30 = berat_akhir - berat

    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=hari,
            y=proyeksi_berat,
            mode="lines+markers",
            line=dict(color="#0f766e", width=3.5),
            marker=dict(size=5, color="#14b8a6"),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.12)",
            name="Estimasi Berat Badan (kg)",
        )
    )
    fig_line.update_layout(
        height=310,
        margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Plus Jakarta Sans", color="#0f172a"),
        xaxis=dict(title="Hari ke-", showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(title="Berat Badan (kg)", showgrid=True, gridcolor="#f1f5f9"),
        annotations=[
            dict(
                x=31,
                y=berat_akhir,
                text=f"Hari 31: {berat_akhir:.1f} kg ({selisih_30:+.1f} kg)",
                showarrow=True,
                arrowhead=2,
                ax=-75,
                ay=-30,
                bgcolor="#0f766e",
                font=dict(color="#ffffff", size=11),
            )
        ],
    )
    with st.container(border=True):
        st.plotly_chart(fig_line, width="stretch", config={"displayModeBar": False})

with tab3:
    eval_json_path = "results/evaluation_summary.json"
    with st.container(border=True):
        st.markdown("#### Perbandingan Arsitektur Model: Baseline (1-Fitur) vs Upgrade (Multi-Fitur 4D)")
        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)

            b = eval_data["baseline_1d"]
            u = eval_data["upgraded_4d"]

            c_a, c_b, c_c, c_d = st.columns(4)
            c_a.metric("Avg Multi-Nutrient Match", f"{u['avg_multi_match_pct']:.1f}%", f"+{u['avg_multi_match_pct'] - b['avg_multi_match_pct']:.1f}% vs Baseline")
            c_b.metric("MAE Protein (g)", f"{u['mae_protein_g']:.2f} g", f"{u['mae_protein_g'] - b['mae_protein_g']:+.2f} g", delta_color="inverse")
            c_c.metric("MAE Karbohidrat (g)", f"{u['mae_carbs_g']:.2f} g", f"{u['mae_carbs_g'] - b['mae_carbs_g']:+.2f} g", delta_color="inverse")
            c_d.metric("MAE Lemak (g)", f"{u['mae_fat_g']:.2f} g", f"{u['mae_fat_g'] - b['mae_fat_g']:+.2f} g", delta_color="inverse")

            comp_df = pd.DataFrame(
                [
                    {
                        "Model": "Baseline KNN (1-Fitur: Calories)",
                        "Multi-Nutrient Match (%)": round(b["avg_multi_match_pct"], 2),
                        "MAE Kalori (kkal)": round(b["mae_calories"], 2),
                        "MAE Protein (g)": round(b["mae_protein_g"], 2),
                        "MAE Karbo (g)": round(b["mae_carbs_g"], 2),
                        "MAE Lemak (g)": round(b["mae_fat_g"], 2),
                        "Waktu Inferensi (ms)": round(b["avg_latency_ms"], 2),
                    },
                    {
                        "Model": "Upgraded Weighted KNN (4-Fitur + StandardScaler)",
                        "Multi-Nutrient Match (%)": round(u["avg_multi_match_pct"], 2),
                        "MAE Kalori (kkal)": round(u["mae_calories"], 2),
                        "MAE Protein (g)": round(u["mae_protein_g"], 2),
                        "MAE Karbo (g)": round(u["mae_carbs_g"], 2),
                        "MAE Lemak (g)": round(u["mae_fat_g"], 2),
                        "Waktu Inferensi (ms)": round(u["avg_latency_ms"], 2),
                    },
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.caption(f"Dihitung dari {eval_data['num_scenarios']} skenario profil pengguna beragam (Defisit, Normal, Surplus, dan filter alergi/halal) melalui evaluate_model.py.")
        else:
            st.info("Jalankan `python evaluate_model.py` untuk menghasilkan data benchmark perbandingan Baseline vs Model Upgrade.")
