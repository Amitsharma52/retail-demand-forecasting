"""
app.py — AI-Based Retail Demand Forecasting, Inventory Optimization, and Explainable AI Decision-Support System.
"Research-Grade Enterprise Retail Intelligence, Probabilistic Inventory Optimization & Explainable AI Decision Microservice."

Features:
- Multi-Model Quantile Ensembles (LightGBM + XGBoost + CatBoost + Seasonal Naive)
- Dynamic Validation-Weighted Ensemble with Inverse Loss Optimization
- Finite-Sample Conformalized Quantile Regression (CQR) Calibration
- Probabilistic Inventory Optimization: Tail Stockout Risk P(Demand > I_pos), Expected Fill Rate, Overstock Expectation
- ABC-XYZ 9-Box Portfolio Segmentation with Strategy Recommendations
- Real-Time Model Drift & Covariate Shift Monitoring (Population Stability Index PSI, KS-test, Tracking Signal)
- Commercial Supplier Purchase Order Engine (Case Pack Rounding, MOQ, ReportLab PDF / CSV)
- Historical Inventory Policy Simulator & Financial Backtesting
- Custom Merchant POS Ingestion Pipeline & Diagnostic Health Auditor
- Game-Theoretic TreeSHAP Explainability & Grounded Plain-Language Rationales
- Production REST API Microservice Integration
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config
from src.data_pipeline import (
    load_and_preprocess,
    load_processed,
    save_processed,
)
from src.train_model import (
    run_training_pipeline,
    load_models,
    models_exist,
)
from src.forecasting import generate_forecast, seasonal_naive_forecast
from src.evaluation import format_metrics_table
from src.inventory import InventoryInputs, compute_inventory
from src.explainability import (
    is_shap_available,
    global_feature_importance,
    local_shap_explanation,
    generate_rationale,
)
from src.conformal import (
    fit_conformal_calibrator,
    apply_conformal_calibration,
    calibrate_forecast_dataframe,
    evaluate_conformal_calibration,
)
from src.simulation import (
    CostParameters,
    PolicyType,
    run_comparative_simulation,
    format_simulation_comparison_table,
    simulate_policy,
)
from src.benchmarks import (
    run_walk_forward_benchmark,
    XGB_AVAILABLE,
)
from src.po_generator import (
    SupplierInfo,
    PurchaseOrderItem,
    PurchaseOrder,
    create_purchase_order,
    export_po_to_dataframe,
    export_po_to_csv_string,
    generate_po_pdf,
)
from src.custom_data import (
    ingest_merchant_dataset,
    generate_custom_features,
    identify_columns,
)
from src.segmentation import (
    classify_abc_xyz,
    generate_segmentation_matrix_summary,
    SEGMENT_POLICIES,
)
from src.probabilistic_inventory import (
    ProbabilisticInventoryInputs,
    compute_probabilistic_inventory,
)
from src.drift_monitor import (
    audit_dataset_drift,
    calculate_psi,
    calculate_tracking_signal,
)
from src.forecasting_ensemble import (
    HybridQuantileEnsemble,
    CATBOOST_AVAILABLE,
)
from src.feature_selection import (
    run_automated_feature_selection,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Based Retail Demand Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Enterprise Visual Design System (CSS) ───────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Force Light Streamlit Top Header */
    header[data-testid="stHeader"] {
        background-color: #F3F4F6 !important;
        color: #172033 !important;
    }
    header[data-testid="stHeader"] svg,
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] a {
        color: #172033 !important;
        fill: #172033 !important;
    }
    
    /* Base theme background & text */
    .stApp {
        background-color: #F3F4F6 !important;
        color: #172033 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }

    /* Streamlit Main Markdown & Paragraphs default text color */
    .stApp p, .stApp span, .stApp label, .stApp div {
        color: #172033;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Top padding & content container layout */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1240px !important;
    }
    
    /* Fixed Vertical Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E5E7EB !important;
        box-shadow: 1px 0 3px rgba(0, 0, 0, 0.02) !important;
    }
    [data-testid="stSidebar"] * {
        color: #172033 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] caption {
        color: #64748B !important;
    }

    /* Sidebar Radio Navigation Item Styling */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.25rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        padding: 0.55rem 0.85rem !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.15s ease-in-out !important;
        display: flex !important;
        align-items: center !important;
    }

    /* Hide the circular radio indicator */
    [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }

    /* Default inactive nav text */
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label span,
    [data-testid="stSidebar"] [data-testid="stRadio"] label div {
        color: #475569 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }

    /* Hover nav item */
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background-color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover span {
        color: #172033 !important;
    }

    /* Active navigation item: light blue background and blue text */
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked),
    [data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {
        background-color: #EFF6FF !important;
        border: 1px solid #DBEAFE !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) span,
    [data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] span,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] span {
        color: #3478F6 !important;
        font-weight: 600 !important;
    }

    /* Clean Enterprise Cards */
    .sw-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04), 0 1px 2px rgba(0, 0, 0, 0.02);
        margin-bottom: 1.25rem;
    }
    
    .sw-card-highlight {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #3478F6;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 5px rgba(52, 120, 246, 0.05);
        margin-bottom: 1.25rem;
    }
    
    .sw-card-warning {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #E6A23C;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 5px rgba(230, 162, 60, 0.05);
        margin-bottom: 1.25rem;
    }

    .sw-action-title {
        font-size: 0.75rem;
        font-weight: 700;
        color: #3478F6;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .sw-action-main {
        font-size: 1.35rem;
        font-weight: 700;
        color: #172033;
        margin-bottom: 0.4rem;
        line-height: 1.25;
    }
    .sw-action-desc {
        font-size: 0.9rem;
        color: #475569;
        line-height: 1.5;
    }

    /* Metric Boxes (KPI cards) */
    .sw-metric-box {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        height: 100%;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04), 0 1px 2px rgba(0, 0, 0, 0.02);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .sw-metric-box:hover {
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.06), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    }
    .sw-metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.4rem;
    }
    .sw-metric-val {
        font-size: 1.95rem;
        font-weight: 700;
        color: #172033;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .sw-metric-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.4rem;
        line-height: 1.35;
    }

    /* Status Badges */
    .sw-badge-green {
        display: inline-block;
        background-color: #ECFDF5;
        color: #20A477;
        border: 1px solid #A7F3D0;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        text-transform: uppercase;
    }
    .sw-badge-orange {
        display: inline-block;
        background-color: #FFFBEB;
        color: #E6A23C;
        border: 1px solid #FDE68A;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        text-transform: uppercase;
    }
    .sw-badge-red {
        display: inline-block;
        background-color: #FEF2F2;
        color: #E45B63;
        border: 1px solid #FECACA;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        text-transform: uppercase;
    }
    .sw-badge-blue {
        display: inline-block;
        background-color: #EFF6FF;
        color: #3478F6;
        border: 1px solid #BFDBFE;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        text-transform: uppercase;
    }

    /* Buttons */
    .stButton > button[kind="primary"] {
        background-color: #3478F6 !important;
        border-color: #3478F6 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.875rem !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.1rem !important;
        box-shadow: 0 1px 2px rgba(52, 120, 246, 0.2) !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
        box-shadow: 0 2px 4px rgba(52, 120, 246, 0.3) !important;
    }
    .stButton > button:not([kind="primary"]) {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        color: #172033 !important;
        font-weight: 500 !important;
        font-size: 0.875rem !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.1rem !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton > button:not([kind="primary"]):hover {
        background-color: #F8FAFC !important;
        border-color: #CBD5E1 !important;
        color: #0F172A !important;
    }

    /* Input Fields & Forms */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
        color: #172033 !important;
        font-size: 0.875rem !important;
    }
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus,
    .stSelectbox > div > div:focus-within {
        border-color: #3478F6 !important;
        box-shadow: 0 0 0 2px rgba(52, 120, 246, 0.15) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border-bottom: 1px solid #E5E7EB !important;
        gap: 0.5rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #64748B !important;
        font-weight: 500 !important;
        font-size: 0.875rem !important;
        padding: 0.5rem 1rem !important;
        border: none !important;
        border-radius: 6px 6px 0 0 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #3478F6 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #3478F6 !important;
        background-color: transparent !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        color: #172033 !important;
    }

    /* Dataframe containers */
    [data-testid="stDataFrame"] {
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        background-color: #FFFFFF !important;
    }

    /* Download buttons */
    [data-testid="stDownloadButton"] > button {
        background-color: #3478F6 !important;
        border-color: #3478F6 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.875rem !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.1rem !important;
        box-shadow: 0 1px 2px rgba(52, 120, 246, 0.2) !important;
        transition: all 0.15s ease-in-out !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: #FFFFFF !important;
        border: 2px dashed #DBEAFE !important;
        border-radius: 10px !important;
        padding: 1rem !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #3478F6 !important;
        background-color: #EFF6FF !important;
    }

    /* Alert / Info / Warning / Success boxes */
    [data-testid="stAlert"] {
        border-radius: 8px !important;
        font-size: 0.875rem !important;
    }
    [data-testid="stAlert"][data-baseweb="notification"] {
        border-left-width: 4px !important;
    }
    .stSuccess {
        background-color: #ECFDF5 !important;
        border-left: 4px solid #20A477 !important;
        border-radius: 8px !important;
        color: #065F46 !important;
    }
    .stInfo {
        background-color: #EFF6FF !important;
        border-left: 4px solid #3478F6 !important;
        border-radius: 8px !important;
        color: #1E40AF !important;
    }
    .stWarning {
        background-color: #FFFBEB !important;
        border-left: 4px solid #E6A23C !important;
        border-radius: 8px !important;
        color: #92400E !important;
    }
    .stError {
        background-color: #FEF2F2 !important;
        border-left: 4px solid #E45B63 !important;
        border-radius: 8px !important;
        color: #991B1B !important;
    }

    /* Slider */
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background-color: #3478F6 !important;
        border-color: #3478F6 !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="progressbar"] {
        background-color: #3478F6 !important;
    }

    /* Select slider active fill */
    [data-testid="stSelectSlider"] [data-baseweb="slider"] div[data-testid="stSlider"] {
        background-color: #3478F6 !important;
    }

    /* Section dividers */
    hr {
        border-color: #E5E7EB !important;
        margin: 1.25rem 0 !important;
    }

    /* Caption text */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #64748B !important;
        font-size: 0.82rem !important;
    }

    /* Spinner */
    [data-testid="stSpinner"] p {
        color: #3478F6 !important;
    }

    /* Code blocks */
    .stCodeBlock {
        background-color: #F8FAFC !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }

    /* Markdown table */
    table {
        border-collapse: collapse !important;
        width: 100% !important;
        font-size: 0.875rem !important;
    }
    thead tr {
        background-color: #F8FAFC !important;
        border-bottom: 2px solid #E5E7EB !important;
    }
    thead th {
        font-weight: 600 !important;
        color: #475569 !important;
        padding: 0.6rem 0.85rem !important;
        text-align: left !important;
    }
    tbody tr {
        border-bottom: 1px solid #F1F5F9 !important;
    }
    tbody tr:hover {
        background-color: #F8FAFC !important;
    }
    tbody td {
        padding: 0.55rem 0.85rem !important;
        color: #172033 !important;
    }

    /* Sidebar bottom version tag */
    .sw-sidebar-footer {
        font-size: 0.72rem;
        color: #94A3B8;
        text-align: center;
        padding: 0.5rem 0;
        letter-spacing: 0.03em;
        border-top: 1px solid #F1F5F9;
        margin-top: 1rem;
    }

    /* Headings hierarchy */
    h1, h2, h3, h4, h5, h6 {
        color: #172033 !important;
        font-weight: 700 !important;
        letter-spacing: -0.015em;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }
    .sw-page-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #172033 !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .sw-page-subtitle {
        font-size: 0.9rem;
        color: #64748B !important;
        margin-bottom: 1.25rem;
        line-height: 1.45;
    }

    /* Section header utility */
    .sw-section-header {
        font-size: 1.0rem;
        font-weight: 700;
        color: #172033;
        letter-spacing: -0.01em;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #E5E7EB;
    }

    /* Metric trend indicator */
    .sw-trend-up { color: #E45B63 !important; font-size: 0.8rem; font-weight: 600; }
    .sw-trend-ok { color: #20A477 !important; font-size: 0.8rem; font-weight: 600; }
    .sw-trend-neutral { color: #64748B !important; font-size: 0.8rem; }

    /* Spinner & loading */
    .stSpinner { color: #3478F6 !important; }
    
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Cached Data & Model Loading
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading store records...")
def get_data() -> tuple[pd.DataFrame, dict, str]:
    if config.PROCESSED_TRAIN.exists():
        try:
            df = load_processed()
            meta = {
                "stores": sorted(df["store_nbr"].unique().tolist()),
                "families": sorted(df["family"].unique().tolist()),
                "date_min": str(df["date"].min().date()),
                "date_max": str(df["date"].max().date()),
                "n_rows": len(df),
                "data_source": "real",
            }
            return df, meta, "real"
        except Exception:
            pass

    if config.TRAIN_CSV.exists():
        try:
            df, meta = load_and_preprocess()
            save_processed(df)
            return df, meta, "real"
        except Exception as exc:
            st.error(f"Failed to load Kaggle data: {exc}")

    st.error(
        "⚠️ No data found. Please ensure the Favorita dataset is in `data/raw/` "
        "and run `python train_real_data.py` to preprocess and train models."
    )
    st.stop()


@st.cache_resource(show_spinner="Initializing forecasting models...")
def get_models():
    if models_exist():
        try:
            return load_models()
        except Exception:
            pass

    df, _, _ = get_data()
    run_training_pipeline(df)
    return load_models()


df, meta, data_source = get_data()


# ══════════════════════════════════════════════════════════════════════════════
# Session State Initialization
# ══════════════════════════════════════════════════════════════════════════════

if "nav_page" not in st.session_state or st.session_state.nav_page not in [
    "Home", "Inventory & Risk", "Order Suggestions & PO", "Custom Store Upload", "Sales Trends", "Settings & API Microservice"
]:
    st.session_state.nav_page = "Home"

if "on_hand" not in st.session_state:
    st.session_state.on_hand = 150.0

if "on_order" not in st.session_state:
    st.session_state.on_order = 50.0

if "backorders" not in st.session_state:
    st.session_state.backorders = 0.0

if "review_period" not in st.session_state:
    st.session_state.review_period = 7

if "lead_time" not in st.session_state:
    st.session_state.lead_time = 3

if "service_level" not in st.session_state:
    st.session_state.service_level = 0.95

if "pack_size" not in st.session_state:
    st.session_state.pack_size = 12

if "moq" not in st.session_state:
    st.session_state.moq = 24

if "unit_cost" not in st.session_state:
    st.session_state.unit_cost = 8.50

if "supplier_name" not in st.session_state:
    st.session_state.supplier_name = "Andean Consumer Goods Logistics S.A."


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar — Navigation & Store Selector
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1rem 0;">
        <div style="display: flex; align-items: center; gap: 0.65rem; margin-bottom: 0.35rem;">
            <div style="background-color: #EFF6FF; border: 1px solid #DBEAFE; border-radius: 8px; width: 34px; height: 34px; display: flex; align-items: center; justify-content: center; font-size: 1.15rem; flex-shrink: 0;">
                🛒
            </div>
            <div style="font-size: 1.05rem; font-weight: 700; color: #172033; letter-spacing: -0.02em; line-height: 1.25;">
                Retail Demand AI
            </div>
        </div>
        <div style="font-size: 0.78rem; color: #64748B; font-weight: 500; padding-left: 2px;">
            Inventory Intelligence & Decision Platform
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    nav_options = [
        "Home",
        "Inventory & Risk",
        "Order Suggestions & PO",
        "Custom Store Upload",
        "Sales Trends",
        "Settings & API Microservice",
    ]
    
    def nav_format(opt):
        icons = {
            "Home": "🏠 Home",
            "Inventory & Risk": "📦 Inventory & Risk",
            "Order Suggestions & PO": "📋 Order Suggestions & PO",
            "Custom Store Upload": "📂 Custom Store Upload",
            "Sales Trends": "📈 Sales Trends",
            "Settings & API Microservice": "⚙️ Settings & REST API",
        }
        return icons.get(opt, opt)

    selected_nav = st.radio(
        "Navigation",
        options=nav_options,
        index=nav_options.index(st.session_state.nav_page) if st.session_state.nav_page in nav_options else 0,
        format_func=nav_format,
        label_visibility="collapsed",
    )
    st.session_state.nav_page = selected_nav

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 0.4rem;">
        🎯 Product & Store Selector
    </div>
    """, unsafe_allow_html=True)
    
    stores = sorted(df["store_nbr"].unique().tolist())
    families = sorted(df["family"].unique().tolist())

    if "sel_store" not in st.session_state:
        st.session_state.sel_store = stores[0]
    if "sel_family" not in st.session_state:
        st.session_state.sel_family = families[0]

    chosen_store = st.selectbox(
        "Store Location",
        options=stores,
        index=stores.index(st.session_state.sel_store) if st.session_state.sel_store in stores else 0,
        format_func=lambda s: f"Store {s}",
        key="sidebar_store_picker",
    )
    chosen_family = st.selectbox(
        "Product Category (Family)",
        options=families,
        index=families.index(st.session_state.sel_family) if st.session_state.sel_family in families else 0,
        key="sidebar_family_picker",
    )
    st.session_state.sel_store = chosen_store
    st.session_state.sel_family = chosen_family

    # Sidebar footer version tag
    st.markdown("---")
    st.markdown("""
    <div class="sw-sidebar-footer">
        AI Retail Demand v3.0 · Research Edition<br>
        LightGBM · XGBoost · CatBoost · CQR
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Shared Computations (Forecast, Probabilistic Inventory, and Risk Engine)
# ══════════════════════════════════════════════════════════════════════════════

sel_store = st.session_state.sel_store
sel_family = st.session_state.sel_family

H = int(st.session_state.review_period + st.session_state.lead_time)
calc_horizon = max(H, 7)

if not models_exist():
    st.warning("Models not yet loaded. Initializing...")
    run_training_pipeline(df)

q10_model, q50_model, q90_model, model_meta = get_models()

try:
    fc_df = generate_forecast(
        history_df=df,
        q10_model=q10_model,
        q50_model=q50_model,
        q90_model=q90_model,
        meta=model_meta,
        store_nbr=sel_store,
        family=sel_family,
        horizon=calc_horizon,
    )
    base_df = seasonal_naive_forecast(df, sel_store, sel_family, horizon=calc_horizon)

    # Probabilistic Inventory Calculations
    prob_inputs = ProbabilisticInventoryInputs(
        on_hand=st.session_state.on_hand,
        on_order=st.session_state.on_order,
        backorders=st.session_state.backorders,
        review_period=st.session_state.review_period,
        lead_time=st.session_state.lead_time,
        target_service_level=st.session_state.service_level,
        unit_cost=st.session_state.unit_cost,
        selling_price=st.session_state.unit_cost * 1.6,
    )
    prob_res = compute_probabilistic_inventory(prob_inputs, fc_df)
    
    seven_day_demand = float(fc_df["pred_q50"].iloc[:7].sum())
    daily_rate = max(0.1, prob_res.expected_demand_horizon_DH / max(1, prob_res.protection_horizon_H))
    days_remaining = round(st.session_state.on_hand / daily_rate, 1)

except Exception as err:
    st.error(f"Error computing store forecasts: {err}")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 1: Home — Operational Posture & Risk Alerts
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.nav_page == "Home":
    st.markdown('<div class="sw-page-title">Operational Posture & Inventory Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Real-time stock posture, tail stockout probabilities, upcoming demand, and procurement action items.</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 10px; padding: 0.85rem 1.25rem; margin-bottom: 1.25rem; font-size: 0.88rem; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
        <div>
            <span style="color: #64748B;">Active Selection:</span> 
            <strong style="color: #172033;">Store {sel_store}</strong> — <strong style="color: #3478F6;">{sel_family}</strong>
        </div>
        <div style="color: #64748B; font-size: 0.82rem;">
            Protection Horizon: <strong style="color: #172033;">{prob_res.protection_horizon_H} Days</strong> (Review: {st.session_state.review_period}d + Lead: {st.session_state.lead_time}d)
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        needs_order = prob_res.recommended_order_quantity > 0
        status_badge = '<span class="sw-badge-orange">Needs Reorder</span>' if needs_order else '<span class="sw-badge-green">Stock Healthy</span>'
        st.markdown(f"""
        <div class="sw-metric-box">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="sw-metric-label">Recommended Order</div>
                {status_badge}
            </div>
            <div class="sw-metric-val">{prob_res.recommended_order_quantity:,.0f} <span style="font-size: 1rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">Target S = {prob_res.target_level_S:.0f} (Reorder pt s = {prob_res.reorder_point_s:.0f})</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Current Stock on Hand</div>
            <div class="sw-metric-val">{st.session_state.on_hand:,.0f} <span style="font-size: 1rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">Physical warehouse & shelf inventory</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        risk_badge = '<span class="sw-badge-red">Elevated</span>' if prob_res.stockout_probability_pct > 20 else '<span class="sw-badge-green">Low</span>'
        risk_color = '#E45B63' if prob_res.stockout_probability_pct > 20 else '#20A477'
        st.markdown(f"""
        <div class="sw-metric-box">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="sw-metric-label">Tail Stockout Risk</div>
                {risk_badge}
            </div>
            <div class="sw-metric-val" style="color: {risk_color};">{prob_res.stockout_probability_pct:.1f}%</div>
            <div class="sw-metric-sub">Expected Fill Rate: <strong style="color: #172033;">{prob_res.expected_fill_rate_pct:.1f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">7-Day Projected Sales</div>
            <div class="sw-metric-val">~{seven_day_demand:,.0f} <span style="font-size: 1rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">LightGBM Q50 median demand</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    action_card_class = "sw-card-highlight"
    action_title = "PROCUREMENT DECISION ADVICE"
    action_headline = prob_res.risk_urgency_tier
    action_desc = prob_res.detailed_explanation

    st.markdown(f"""
    <div class="{action_card_class}">
        <div class="sw-action-title">{action_title}</div>
        <div class="sw-action-main">{action_headline}</div>
        <div class="sw-action-desc">{action_desc}</div>
    </div>
    """, unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([2, 2, 4])
    with btn_col1:
        if st.button("Generate Purchase Order (PO) →", type="primary", use_container_width=True):
            st.session_state.nav_page = "Order Suggestions & PO"
            st.rerun()
    with btn_col2:
        if st.button("View Detailed Inventory & Risk →", use_container_width=True):
            st.session_state.nav_page = "Inventory & Risk"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Probabilistic Multi-Step Demand Projection")
    st.caption("Green depicts observed store transactions; blue illustrates upcoming probabilistic quantile uncertainty bands [Q10 to Q90].")

    hist_tail = df[(df["store_nbr"] == sel_store) & (df["family"] == sel_family)].sort_values("date").tail(21)
    fc_preview = fc_df.iloc[:7]

    fig_prev = go.Figure()
    fig_prev.add_trace(go.Scatter(
        x=hist_tail["date"],
        y=hist_tail["sales"],
        mode="lines",
        name="Observed Store Sales",
        line=dict(color="#20A477", width=2.2),
    ))
    fig_prev.add_trace(go.Scatter(
        x=pd.concat([fc_preview["date"], fc_preview["date"][::-1]]),
        y=pd.concat([fc_preview["pred_q90"], fc_preview["pred_q10"][::-1]]),
        fill="toself",
        fillcolor="rgba(52, 120, 246, 0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% Prediction Interval [Q10, Q90]",
        hoverinfo="skip",
    ))
    fig_prev.add_trace(go.Scatter(
        x=fc_preview["date"],
        y=fc_preview["pred_q50"],
        mode="lines+markers",
        name="Median Forecast (Q50)",
        line=dict(color="#3478F6", width=2.5),
        marker=dict(size=6, color="#3478F6"),
    ))
    fig_prev.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=10, b=10),
        height=320,
        hovermode="x unified",
        font=dict(family="Inter, sans-serif", color="#64748B"),
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color="#64748B", size=11)),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, title="Daily Units", titlefont=dict(color="#64748B", size=12), tickfont=dict(color="#64748B", size=11)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#475569", size=11)),
    )
    st.plotly_chart(fig_prev, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 2: Inventory & Risk — Probabilistic Optimization
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Inventory & Risk":
    st.markdown('<div class="sw-page-title">Probabilistic Inventory Register & Tail-Risk Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Quantify tail stockout probabilities, expected shortage, and overstock exposure under probabilistic demand.</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 10px; padding: 0.85rem 1.25rem; margin-bottom: 1.25rem; font-size: 0.88rem; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
        <div>
            <span style="color: #64748B;">Evaluating Product Category:</span> 
            <strong style="color: #172033;">Store {sel_store}</strong> — <strong style="color: #3478F6;">{sel_family}</strong>
        </div>
        <div style="color: #64748B; font-size: 0.82rem;">
            Lead Time: <strong style="color: #172033;">{st.session_state.lead_time} Days</strong> | Review Cycle: <strong style="color: #172033;">{st.session_state.review_period} Days</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Stockout Probability</div>
            <div class="sw-metric-val" style="color: {'#E45B63' if prob_res.stockout_probability_pct > 20 else '#20A477'};">{prob_res.stockout_probability_pct:.1f}%</div>
            <div class="sw-metric-sub">P(Demand > Net Position)</div>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Expected Fill Rate</div>
            <div class="sw-metric-val">{prob_res.expected_fill_rate_pct:.1f}%</div>
            <div class="sw-metric-sub">Expected demand satisfied</div>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Dynamic Reorder Point (s)</div>
            <div class="sw-metric-val">{prob_res.reorder_point_s:.0f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">Lead time demand + buffer</div>
        </div>
        """, unsafe_allow_html=True)
    with r4:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Target Level (S)</div>
            <div class="sw-metric-val" style="color: #3478F6;">{prob_res.target_level_S:.0f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">Horizon demand + Safety stock ({prob_res.safety_stock}u)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Planning Parameters & Cost Factors")
    with st.form("inventory_form"):
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            new_on_hand = st.number_input(
                "Current stock on hand (units)",
                min_value=0.0,
                value=float(st.session_state.on_hand),
                step=10.0,
            )
            new_on_order = st.number_input(
                "Units already on order",
                min_value=0.0,
                value=float(st.session_state.on_order),
                step=10.0,
            )
        with col_s2:
            new_backorders = st.number_input(
                "Outstanding customer backorders",
                min_value=0.0,
                value=float(st.session_state.backorders),
                step=5.0,
            )
            new_review = st.number_input(
                "Review period (days, R)",
                min_value=1,
                max_value=30,
                value=int(st.session_state.review_period),
                step=1,
            )
        with col_s3:
            new_lead = st.number_input(
                "Supplier lead time (days, L)",
                min_value=1,
                max_value=30,
                value=int(st.session_state.lead_time),
                step=1,
            )
            new_svc = st.select_slider(
                "Cycle service level target",
                options=[0.85, 0.90, 0.95, 0.98, 0.99],
                value=float(st.session_state.service_level),
                format_func=lambda x: f"{int(x*100)}% Service Level",
            )

        submit_btn = st.form_submit_button("Recalculate Probabilistic Plan", type="primary")
        if submit_btn:
            st.session_state.on_hand = new_on_hand
            st.session_state.on_order = new_on_order
            st.session_state.backorders = new_backorders
            st.session_state.review_period = new_review
            st.session_state.lead_time = new_lead
            st.session_state.service_level = new_svc
            st.success("Parameters saved and probabilistic risks recalculated!")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 3: Order Suggestions & Purchase Order Generator
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Order Suggestions & PO":
    st.markdown('<div class="sw-page-title">Order Suggestions & Supplier PO Generator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Algorithmic replenishment transformed into commercial, supplier-ready purchase orders.</div>', unsafe_allow_html=True)

    order_qty = prob_res.recommended_order_quantity
    
    st.markdown(f"""
    <div class="sw-card-highlight">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <div class="sw-action-title">ALGORITHMIC REORDER RECOMMENDATION FOR {sel_family}</div>
                <div style="font-size: 2.5rem; font-weight: 700; color: #3478F6; line-height: 1.1; letter-spacing: -0.02em;">
                    {order_qty:,.0f} <span style="font-size: 1.15rem; font-weight: 500; color: #64748B;">units</span>
                </div>
            </div>
            <span class="{'sw-badge-green' if order_qty > 0 else 'sw-badge-blue'}" style="font-size: 0.85rem; padding: 0.35rem 0.75rem;">
                { 'PO Recommended' if order_qty > 0 else 'Stock Adequate' }
            </span>
        </div>
        <div style="font-size: 0.92rem; color: #475569; margin-top: 0.8rem; line-height: 1.5;">
            Dynamic Reorder Point <em>s</em> = <strong style="color: #172033;">{prob_res.reorder_point_s:.0f} units</strong>. Target level <em>S</em> = <strong style="color: #172033;">{prob_res.target_level_S:.0f} units</strong>. Current position is <strong style="color: #172033;">{prob_res.net_inventory_position:.0f} units</strong>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Commercial Procurement Constraints")
    with st.expander("⚙️ Distributor & Packaging Configuration", expanded=True):
        po_c1, po_c2, po_c3, po_c4 = st.columns(4)
        with po_c1:
            pack_size = st.number_input("Case Pack Size (units/case)", min_value=1, value=int(st.session_state.pack_size), step=1)
        with po_c2:
            moq = st.number_input("Minimum Order Qty (MOQ)", min_value=0, value=int(st.session_state.moq), step=12)
        with po_c3:
            unit_cost = st.number_input("Distributor Unit Cost ($)", min_value=0.1, value=float(st.session_state.unit_cost), step=0.5)
        with po_c4:
            sup_name = st.text_input("Supplier Profile", value=st.session_state.supplier_name)

        st.session_state.pack_size = pack_size
        st.session_state.moq = moq
        st.session_state.unit_cost = unit_cost
        st.session_state.supplier_name = sup_name

    supplier = SupplierInfo(name=sup_name)
    po_item_dict = {
        "family": sel_family,
        "raw_recommended_qty": order_qty,
        "pack_size": pack_size,
        "moq": moq,
        "unit_cost": unit_cost,
        "lead_time_days": st.session_state.lead_time,
    }
    po = create_purchase_order(store_nbr=sel_store, replenishment_items=[po_item_dict], supplier=supplier)
    po_item = po.items[0]

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Official Purchase Order Preview")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Cases Ordered</div>
            <div class="sw-metric-val">{po_item.cases_ordered:,} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">cases</span></div>
            <div class="sw-metric-sub">{pack_size} units per case</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Final Units Transmitted</div>
            <div class="sw-metric-val">{po_item.rounded_units:,} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">units</span></div>
            <div class="sw-metric-sub">MOQ: {moq} units enforced</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Total Purchase Valuation</div>
            <div class="sw-metric-val">${po.total_cost:,.2f}</div>
            <div class="sw-metric-sub">${unit_cost:.2f} per unit wholesale</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="sw-metric-box">
            <div class="sw-metric-label">Expected Delivery ETA</div>
            <div class="sw-metric-val" style="font-size: 1.4rem; color: #3478F6;">{po_item.expected_delivery_date}</div>
            <div class="sw-metric-sub">{st.session_state.lead_time} days supplier lead time</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    po_df = export_po_to_dataframe(po)
    st.dataframe(po_df, hide_index=True, use_container_width=True)

    down_col1, down_col2, _ = st.columns([2.5, 2, 3])
    with down_col1:
        pdf_bytes = generate_po_pdf(po)
        st.download_button(
            label="📄 Download Official Supplier PO (PDF)",
            data=pdf_bytes,
            file_name=f"{po.po_number}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with down_col2:
        csv_str = export_po_to_csv_string(po)
        st.download_button(
            label="📊 Export PO as CSV",
            data=csv_str,
            file_name=f"{po.po_number}.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 4: Custom Store Upload
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Custom Store Upload":
    st.markdown('<div class="sw-page-title">Custom Store / Merchant POS Ingestion</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Upload your own Point-of-Sale (POS) or inventory CSV/Excel exports for automated forecasting and replenishment planning.</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Sales / Transaction File (.csv, .xlsx)",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is not None:
        try:
            fmt = "excel" if uploaded_file.name.endswith((".xlsx", ".xls")) else "csv"
            raw_bytes = uploaded_file.read()
            reg_df, report = ingest_merchant_dataset(io.BytesIO(raw_bytes), file_format=fmt)

            st.markdown("### Ingestion & Data Health Audit")
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                status_color = "sw-badge-green" if report.is_valid else "sw-badge-orange"
                st.markdown(f"""
                <div class="sw-metric-box">
                    <div class="sw-metric-label">Pipeline Status</div>
                    <div style="margin-top:0.3rem;"><span class="{status_color}">{'Validated' if report.is_valid else 'Failed'}</span></div>
                    <div class="sw-metric-sub">{report.status_message}</div>
                </div>
                """, unsafe_allow_html=True)
            with h2:
                st.markdown(f"""
                <div class="sw-metric-box">
                    <div class="sw-metric-label">Timeline Span</div>
                    <div class="sw-metric-val">{report.total_days} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">days</span></div>
                    <div class="sw-metric-sub">{report.min_date} to {report.max_date}</div>
                </div>
                """, unsafe_allow_html=True)
            with h3:
                st.markdown(f"""
                <div class="sw-metric-box">
                    <div class="sw-metric-label">Categories / Stores</div>
                    <div class="sw-metric-val">{report.family_count} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">items</span></div>
                    <div class="sw-metric-sub">Across {report.store_count} store location(s)</div>
                </div>
                """, unsafe_allow_html=True)
            with h4:
                st.markdown(f"""
                <div class="sw-metric-box">
                    <div class="sw-metric-label">Zero-Sales Ratio</div>
                    <div class="sw-metric-val">{report.zero_sales_pct*100:.1f}%</div>
                    <div class="sw-metric-sub">Intermittent demand factor</div>
                </div>
                """, unsafe_allow_html=True)

            if report.warnings:
                for w in report.warnings:
                    st.warning(f"Auditor Note: {w}")

            st.markdown("### Regularized Merchant Dataset Preview")
            st.dataframe(reg_df.head(20), use_container_width=True)

        except Exception as e:
            st.error(f"Failed to process custom file: {e}")
    else:
        st.info("💡 **Ready for real data**: Export recent sales transactions from Square, Shopify, Lightspeed, or SAP and upload them directly.")


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 8: Sales Trends
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Sales Trends":
    st.markdown('<div class="sw-page-title">Sales Trends & Historical Volume</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Analyze historical demand patterns and upcoming multi-day forecasts.</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 10px; padding: 0.85rem 1.25rem; margin-bottom: 1.25rem; font-size: 0.88rem; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
        <div>
            <span style="color: #64748B;">Viewing:</span>
            <strong style="color: #172033;">Store {sel_store}</strong> — <strong style="color: #3478F6;">{sel_family}</strong>
        </div>
        <div style="color: #64748B; font-size: 0.82rem;">
            Last <strong style="color: #172033;">60 days</strong> observed + <strong style="color: #3478F6;">7-day</strong> AI forecast
        </div>
    </div>
    """, unsafe_allow_html=True)

    series_df = df[(df["store_nbr"] == sel_store) & (df["family"] == sel_family)].sort_values("date")
    hist_view = series_df.tail(60)

    fig_trends = go.Figure()
    fig_trends.add_trace(go.Scatter(
        x=hist_view["date"],
        y=hist_view["sales"],
        mode="lines",
        name="Observed Store Sales",
        line=dict(color="#20A477", width=2.2),
    ))
    fig_trends.add_trace(go.Scatter(
        x=pd.concat([fc_df["date"][:7], fc_df["date"][:7][::-1]]),
        y=pd.concat([fc_df["pred_q90"][:7], fc_df["pred_q10"][:7][::-1]]),
        fill="toself",
        fillcolor="rgba(52, 120, 246, 0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% Prediction Interval [Q10, Q90]",
        hoverinfo="skip",
    ))
    fig_trends.add_trace(go.Scatter(
        x=fc_df["date"][:7],
        y=fc_df["pred_q50"][:7],
        mode="lines+markers",
        name="Median Forecast (Q50)",
        line=dict(color="#3478F6", width=2.6),
        marker=dict(size=6, color="#3478F6"),
    ))

    fig_trends.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
        hovermode="x unified",
        font=dict(family="Inter, sans-serif", color="#64748B"),
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, title="Date", titlefont=dict(color="#64748B", size=12), tickfont=dict(color="#64748B", size=11)),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False, title="Units Sold", titlefont=dict(color="#64748B", size=12), tickfont=dict(color="#64748B", size=11)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#475569", size=11)),
    )
    st.plotly_chart(fig_trends, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 6: Settings & REST API Microservice
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Settings & API Microservice":
    st.markdown('<div class="sw-page-title">Settings & REST API Integration</div>', unsafe_allow_html=True)
    st.markdown('<div class="sw-page-subtitle">Configure application settings and integrate with external ERP/POS systems via FastAPI.</div>', unsafe_allow_html=True)

    # Current selection info banner
    st.markdown(f"""
    <div style="background-color: #EFF6FF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 0.85rem 1.25rem; margin-bottom: 1.25rem; font-size: 0.88rem; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 1px 2px rgba(52, 120, 246, 0.05);">
        <div>
            <span style="color: #3478F6; font-weight: 600;">ℹ️ Current Active Selection:</span>
            <strong style="color: #172033; margin-left: 0.4rem;">Store {sel_store}</strong> — <strong style="color: #3478F6;">{sel_family}</strong>
        </div>
        <div style="color: #64748B; font-size: 0.82rem;">
            Use dropdowns below to change the active store &amp; product
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("settings_form"):
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            sel_st = st.selectbox(
                "Select Store Location",
                options=stores,
                index=stores.index(st.session_state.sel_store) if st.session_state.sel_store in stores else 0,
            )
        with col_c2:
            sel_fm = st.selectbox(
                "Select Product Category",
                options=families,
                index=families.index(st.session_state.sel_family) if st.session_state.sel_family in families else 0,
            )

        save_btn = st.form_submit_button("Apply Selection", type="primary")
        if save_btn:
            st.session_state.sel_store = sel_st
            st.session_state.sel_family = sel_fm
            st.session_state.sidebar_store_picker = sel_st
            st.session_state.sidebar_family_picker = sel_fm
            st.success("✅ Target store and category updated!")
            st.rerun()

    st.markdown("---")
    st.markdown("### Production REST API Microservice (`api.py`)")

    api_t1, api_t2, api_t3 = st.tabs(["Endpoints Summary", "Example cURL Commands", "Model Retrain"])
    with api_t1:
        st.markdown("""
        | HTTP Method | Endpoint | Description |
        | :--- | :--- | :--- |
        | `GET` | `/health` | Service health status and uptime |
        | `GET` | `/catalog` | Available stores and product family catalogs |
        | `GET` | `/segmentation` | ABC-XYZ product portfolio 9-box classification |
        | `POST` | `/forecast` | Probabilistic multi-day quantile demand predictions |
        | `POST` | `/ensemble-forecast` | Multi-model hybrid ensemble (LightGBM/XGB/CatBoost) |
        | `POST` | `/replenishment` | Replenishment recommendation ($S, Q$) and stockout risk |
        | `POST` | `/probabilistic-replenishment` | Tail stockout probability, expected fill rate & excess units |
        | `POST` | `/drift-audit` | Population Stability Index (PSI) and covariate drift audit |
        | `POST` | `/purchase-order` | Generates supplier PO with pack rounding & MOQ constraints |
        | `POST` | `/simulate` | Historical discrete-event policy financial backtesting |
        """)
    with api_t2:
        st.markdown("##### Query Probabilistic Replenishment via cURL:")
        st.code("""curl -X POST "http://localhost:8000/probabilistic-replenishment" \\
  -H "Content-Type: application/json" \\
  -d '{"store_nbr": 3, "family": "BEVERAGES", "on_hand": 85, "review_period": 7, "lead_time": 3, "target_service_level": 0.95}'""", language="bash")
        st.markdown("##### Run Statistical Drift Audit:")
        st.code("""curl -X POST "http://localhost:8000/drift-audit" """, language="bash")
    with api_t3:
        st.markdown("Retrain LightGBM forecasting models across all historical store categories:")
        if st.button("Retrain Models Now"):
            with st.spinner("Retraining LightGBM quantile models..."):
                run_training_pipeline(df)
                st.cache_resource.clear()
                st.success("Models retrained and refreshed successfully!")
                st.rerun()
