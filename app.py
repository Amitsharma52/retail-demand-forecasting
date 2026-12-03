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
from src.ui_theme import (
    THEME,
    inject_theme_css,
    render_badge,
    render_kpi_card,
    render_section_header,
    render_top_bar,
    style_plotly_figure,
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

# ── Enterprise SaaS Visual Design System ─────────────────────────────────────
inject_theme_css()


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


CUSTOM_ACTIVE_PATH = config.PROCESSED_DIR / "custom_active.parquet"


def load_active_dataset() -> tuple[pd.DataFrame, dict, str]:
    """Return the active dataset: persisted custom upload if active, else Favorita."""
    if "custom_df" in st.session_state and st.session_state.custom_df is not None:
        cdf = st.session_state.custom_df.copy()
        cdf["date"] = pd.to_datetime(cdf["date"])
        cmeta = {
            "stores": sorted(cdf["store_nbr"].unique().tolist(), key=str),
            "families": sorted(cdf["family"].unique().tolist(), key=str),
            "date_min": str(cdf["date"].min().date()),
            "date_max": str(cdf["date"].max().date()),
            "n_rows": len(cdf),
            "data_source": "custom",
        }
        return cdf, cmeta, "custom"

    if CUSTOM_ACTIVE_PATH.exists():
        try:
            cdf = pd.read_parquet(CUSTOM_ACTIVE_PATH)
            cdf["date"] = pd.to_datetime(cdf["date"])
            st.session_state.custom_df = cdf
            cmeta = {
                "stores": sorted(cdf["store_nbr"].unique().tolist(), key=str),
                "families": sorted(cdf["family"].unique().tolist(), key=str),
                "date_min": str(cdf["date"].min().date()),
                "date_max": str(cdf["date"].max().date()),
                "n_rows": len(cdf),
                "data_source": "custom",
            }
            return cdf, cmeta, "custom"
        except Exception:
            pass

    return get_data()


df, meta, data_source = load_active_dataset()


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
    <div class="saas-brand">
        <div class="saas-brand-logo">🛒</div>
        <div>
            <div class="saas-brand-title">AI-Based Retail Demand Forecasting</div>
            <div class="saas-brand-sub">Inventory Intelligence & XAI Decision Platform</div>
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
            "Home": "🏠  Home",
            "Inventory & Risk": "📦  Inventory & Risk",
            "Order Suggestions & PO": "📋  Order Suggestions & PO",
            "Custom Store Upload": "📂  Custom Store Upload",
            "Sales Trends": "📈  Sales Trends",
            "Settings & API Microservice": "⚙️  Settings & REST API",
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
    st.markdown('<div class="saas-sidebar-label">Store & Product</div>', unsafe_allow_html=True)
    
    stores = sorted(df["store_nbr"].unique().tolist(), key=str)
    families = sorted(df["family"].unique().tolist(), key=str)

    if "sel_store" not in st.session_state or st.session_state.sel_store not in stores:
        st.session_state.sel_store = stores[0]
    if "sel_family" not in st.session_state or st.session_state.sel_family not in families:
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

    if prob_res.stockout_probability_pct > 20:
        inv_status_label, inv_status_tone = "High Stockout Risk", "danger"
    elif prob_res.recommended_order_quantity > 0:
        inv_status_label, inv_status_tone = "Reorder Required", "warning"
    elif prob_res.expected_overstock_units > prob_res.target_level_S * 0.5 and prob_res.target_level_S > 0:
        inv_status_label, inv_status_tone = "Excess Inventory", "accent"
    else:
        inv_status_label, inv_status_tone = "Normal Inventory", "success"

except Exception as err:
    st.error(f"Error computing store forecasts: {err}")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 1: Home — Operational Posture & Risk Alerts
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.nav_page == "Home":
    render_top_bar(
        title="Operational Posture & Inventory Intelligence",
        subtitle="Real-time stock posture, tail stockout probabilities, upcoming demand, and procurement action items.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    st.markdown(f"""
    <div class="saas-context-strip">
        <div>
            <span style="color: {THEME['text_muted']};">Active selection:</span> 
            <strong>Store {sel_store}</strong> — <strong style="color: {THEME['primary']};">{sel_family}</strong>
        </div>
        <div style="color: {THEME['text_muted']}; font-size: 0.82rem;">
            Protection Horizon: <strong>{prob_res.protection_horizon_H} Days</strong> (Review: {st.session_state.review_period}d + Lead: {st.session_state.lead_time}d)
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        needs_order = prob_res.recommended_order_quantity > 0
        render_kpi_card(
            label="Recommended Order",
            value=f"{prob_res.recommended_order_quantity:,.0f}",
            unit="units",
            subtitle=f"Target S = {prob_res.target_level_S:.0f} (Reorder pt s = {prob_res.reorder_point_s:.0f})",
            icon="🛒",
            tone="warning" if needs_order else "success",
            badge_text="Needs Reorder" if needs_order else "Stock Healthy",
            badge_tone="warning" if needs_order else "success",
        )

    with c2:
        render_kpi_card(
            label="Current Stock on Hand",
            value=f"{st.session_state.on_hand:,.0f}",
            unit="units",
            subtitle="Physical warehouse & shelf inventory",
            icon="📦",
            tone="primary",
            badge_text=f"~{days_remaining}d cover",
            badge_tone="muted",
        )

    with c3:
        is_elevated = prob_res.stockout_probability_pct > 20
        render_kpi_card(
            label="Tail Stockout Risk",
            value=f"{prob_res.stockout_probability_pct:.1f}%",
            subtitle=f"Expected Fill Rate: {prob_res.expected_fill_rate_pct:.1f}%",
            icon="🛡️",
            tone="danger" if is_elevated else "success",
            badge_text="Elevated" if is_elevated else "Low Risk",
            badge_tone="danger" if is_elevated else "success",
            value_color=THEME["danger"] if is_elevated else THEME["success"],
        )

    with c4:
        render_kpi_card(
            label="7-Day Projected Sales",
            value=f"~{seven_day_demand:,.0f}",
            unit="units",
            subtitle="LightGBM Q50 median demand",
            icon="📈",
            tone="accent",
            badge_text="7D Forecast",
            badge_tone="accent",
        )

    advice_border = THEME[inv_status_tone]
    st.markdown(f"""
    <div class="saas-advice-card" style="border-left-color: {advice_border};">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <div class="saas-advice-eyebrow">Procurement Decision Advice</div>
            {render_badge(inv_status_label, tone=inv_status_tone)}
        </div>
        <div class="saas-advice-title">{prob_res.risk_urgency_tier}</div>
        <div class="saas-advice-desc">{prob_res.detailed_explanation}</div>
    </div>
    """, unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([2.2, 2.2, 3.6])
    with btn_col1:
        if st.button("Generate Purchase Order (PO) →", type="primary", use_container_width=True):
            st.session_state.nav_page = "Order Suggestions & PO"
            st.rerun()
    with btn_col2:
        if st.button("View Detailed Inventory & Risk →", use_container_width=True):
            st.session_state.nav_page = "Inventory & Risk"
            st.rerun()

    render_section_header(
        title="Probabilistic Multi-Step Demand Projection",
        subtitle="Teal depicts observed store transactions; blue illustrates upcoming probabilistic quantile uncertainty bands [Q10 to Q90].",
        right_badge="LightGBM Quantile",
    )

    hist_tail = df[(df["store_nbr"] == sel_store) & (df["family"] == sel_family)].sort_values("date").tail(21)
    fc_preview = fc_df.iloc[:7]

    fig_prev = go.Figure()
    fig_prev.add_trace(go.Scatter(
        x=hist_tail["date"],
        y=hist_tail["sales"],
        mode="lines",
        name="Observed Store Sales",
        line=dict(color=THEME["success"], width=2.4),
    ))
    fig_prev.add_trace(go.Scatter(
        x=pd.concat([fc_preview["date"], fc_preview["date"][::-1]]),
        y=pd.concat([fc_preview["pred_q90"], fc_preview["pred_q10"][::-1]]),
        fill="toself",
        fillcolor="rgba(59, 130, 246, 0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% Prediction Interval [Q10, Q90]",
        hoverinfo="skip",
    ))
    fig_prev.add_trace(go.Scatter(
        x=fc_preview["date"],
        y=fc_preview["pred_q50"],
        mode="lines+markers",
        name="Median Forecast (Q50)",
        line=dict(color=THEME["accent"], width=2.6),
        marker=dict(size=6, color=THEME["accent"]),
    ))
    style_plotly_figure(fig_prev, y_title="Daily Units", height=340)
    st.plotly_chart(fig_prev, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 2: Inventory & Risk — Probabilistic Optimization
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Inventory & Risk":
    render_top_bar(
        title="Probabilistic Inventory Register & Tail-Risk Analytics",
        subtitle="Quantify tail stockout probabilities, expected shortage, and overstock exposure under probabilistic demand.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    st.markdown(f"""
    <div class="saas-context-strip">
        <div>
            <span style="color: {THEME['text_muted']};">Evaluating Product Category:</span> 
            <strong>Store {sel_store}</strong> — <strong style="color: {THEME['primary']};">{sel_family}</strong>
        </div>
        <div style="color: {THEME['text_muted']}; font-size: 0.82rem;">
            Lead Time: <strong>{st.session_state.lead_time} Days</strong> &nbsp;|&nbsp; Review Cycle: <strong>{st.session_state.review_period} Days</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        is_elevated = prob_res.stockout_probability_pct > 20
        render_kpi_card(
            label="Stockout Probability",
            value=f"{prob_res.stockout_probability_pct:.1f}%",
            subtitle="P(Demand > Net Position)",
            icon="⚠️",
            tone="danger" if is_elevated else "success",
            badge_text="High Risk" if is_elevated else "Within Target",
            badge_tone="danger" if is_elevated else "success",
            value_color=THEME["danger"] if is_elevated else THEME["success"],
        )
    with r2:
        render_kpi_card(
            label="Expected Fill Rate",
            value=f"{prob_res.expected_fill_rate_pct:.1f}%",
            subtitle="Expected demand satisfied",
            icon="✅",
            tone="success",
            badge_text=f"Target {int(st.session_state.service_level * 100)}%",
            badge_tone="muted",
        )
    with r3:
        render_kpi_card(
            label="Dynamic Reorder Point (s)",
            value=f"{prob_res.reorder_point_s:.0f}",
            unit="units",
            subtitle="Lead time demand + buffer",
            icon="🔔",
            tone="warning",
            badge_text="Trigger Line",
            badge_tone="warning",
        )
    with r4:
        render_kpi_card(
            label="Target Level (S)",
            value=f"{prob_res.target_level_S:.0f}",
            unit="units",
            subtitle=f"Horizon demand + Safety stock ({prob_res.safety_stock}u)",
            icon="🎯",
            tone="accent",
            badge_text=f"SS: {prob_res.safety_stock}u",
            badge_tone="accent",
            value_color=THEME["primary"],
        )

    render_section_header(
        title="Planning Parameters & Cost Factors",
        subtitle="Adjust physical stock, supplier lead time, and service level targets to recalculate probabilistic risk.",
    )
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
    render_top_bar(
        title="Order Suggestions & Supplier PO Generator",
        subtitle="Algorithmic replenishment transformed into commercial, supplier-ready purchase orders.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    order_qty = prob_res.recommended_order_quantity
    po_badge = render_badge("PO Recommended" if order_qty > 0 else "Stock Adequate", tone="warning" if order_qty > 0 else "success")
    po_border = THEME["warning"] if order_qty > 0 else THEME["success"]

    st.markdown(f"""
    <div class="saas-advice-card" style="border-left-color: {po_border};">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.75rem;">
            <div>
                <div class="saas-advice-eyebrow">Algorithmic Reorder Recommendation for {sel_family}</div>
                <div style="font-size: 2.25rem; font-weight: 800; color: {THEME['primary']}; line-height: 1.1; font-variant-numeric: tabular-nums;">
                    {order_qty:,.0f} <span style="font-size: 1rem; font-weight: 500; color: {THEME['text_muted']};">units</span>
                </div>
            </div>
            {po_badge}
        </div>
        <div class="saas-advice-desc" style="margin-top: 0.75rem;">
            Dynamic Reorder Point <em>s</em> = <strong>{prob_res.reorder_point_s:.0f} units</strong> &nbsp;|&nbsp; Target level <em>S</em> = <strong>{prob_res.target_level_S:.0f} units</strong> &nbsp;|&nbsp; Current net position is <strong>{prob_res.net_inventory_position:.0f} units</strong>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_section_header(
        title="Commercial Procurement Constraints",
        subtitle="Configure distributor case-pack rounding, minimum order quantities, and wholesale unit pricing.",
    )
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

    render_section_header(
        title="Official Purchase Order Preview",
        subtitle=f"PO #{po.po_number} prepared for {sup_name}.",
        right_badge=f"Lead: {st.session_state.lead_time}d",
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            label="Cases Ordered",
            value=f"{po_item.cases_ordered:,}",
            unit="cases",
            subtitle=f"{pack_size} units per case",
            icon="📦",
            tone="primary",
        )
    with m2:
        render_kpi_card(
            label="Final Units Transmitted",
            value=f"{po_item.rounded_units:,}",
            unit="units",
            subtitle=f"MOQ: {moq} units enforced",
            icon="📋",
            tone="accent",
        )
    with m3:
        render_kpi_card(
            label="Total Purchase Valuation",
            value=f"${po.total_cost:,.2f}",
            subtitle=f"${unit_cost:.2f} per unit wholesale",
            icon="💵",
            tone="success",
        )
    with m4:
        render_kpi_card(
            label="Expected Delivery ETA",
            value=f"{po_item.expected_delivery_date}",
            subtitle=f"{st.session_state.lead_time} days supplier lead time",
            icon="🚚",
            tone="warning",
            value_color=THEME["primary"],
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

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
    render_top_bar(
        title="Custom Store / Merchant POS Ingestion",
        subtitle="Upload your own Point-of-Sale (POS) or inventory CSV/Excel exports for automated forecasting and replenishment planning.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    if data_source == "custom":
        c_strip, c_reset = st.columns([4, 1.5])
        with c_strip:
            st.markdown(f"""
            <div class="saas-context-strip" style="margin-bottom: 0;">
                <div>
                    <strong style="color: {THEME['success']};">Custom Store Data Active</strong> —
                    {len(meta['stores'])} store(s), {len(meta['families'])} product category(ies)
                    ({meta['date_min']} to {meta['date_max']})
                </div>
            </div>
            """, unsafe_allow_html=True)
        with c_reset:
            if st.button("Reset to Default Dataset", use_container_width=True):
                st.session_state.pop("custom_df", None)
                if CUSTOM_ACTIVE_PATH.exists():
                    CUSTOM_ACTIVE_PATH.unlink()
                st.session_state.pop("sel_store", None)
                st.session_state.pop("sel_family", None)
                st.session_state.pop("sidebar_store_picker", None)
                st.session_state.pop("sidebar_family_picker", None)
                st.success("Restored default Corporación Favorita dataset.")
                st.rerun()
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Sales / Transaction File (.csv, .xlsx)",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is not None:
        try:
            fmt = "excel" if uploaded_file.name.endswith((".xlsx", ".xls")) else "csv"
            raw_bytes = uploaded_file.read()
            reg_df, report = ingest_merchant_dataset(io.BytesIO(raw_bytes), file_format=fmt)

            render_section_header(
                title="Ingestion & Data Health Audit",
                subtitle="Automated schema detection, date continuity checks, and sparsity profiling.",
                right_badge="Validated" if report.is_valid else "Needs Review",
            )
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                render_kpi_card(
                    label="Pipeline Status",
                    value="Validated" if report.is_valid else "Failed",
                    subtitle=report.status_message,
                    icon="🛡️",
                    tone="success" if report.is_valid else "warning",
                    badge_text="Ready" if report.is_valid else "Warning",
                    badge_tone="success" if report.is_valid else "warning",
                    value_color=THEME["success"] if report.is_valid else THEME["warning"],
                )
            with h2:
                render_kpi_card(
                    label="Timeline Span",
                    value=f"{report.total_days}",
                    unit="days",
                    subtitle=f"{report.min_date} to {report.max_date}",
                    icon="📅",
                    tone="accent",
                )
            with h3:
                render_kpi_card(
                    label="Categories / Stores",
                    value=f"{report.family_count}",
                    unit="items",
                    subtitle=f"Across {report.store_count} store location(s)",
                    icon="🏬",
                    tone="primary",
                )
            with h4:
                render_kpi_card(
                    label="Zero-Sales Ratio",
                    value=f"{report.zero_sales_pct*100:.1f}%",
                    subtitle="Intermittent demand factor",
                    icon="📊",
                    tone="warning" if report.zero_sales_pct > 0.3 else "success",
                )

            if report.warnings:
                for w in report.warnings:
                    st.warning(f"Auditor Note: {w}")

            if report.is_valid and not reg_df.empty:
                act_col1, _ = st.columns([2.2, 5])
                with act_col1:
                    if st.button("Activate & Save Store Data", type="primary", use_container_width=True):
                        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                        reg_df.to_parquet(CUSTOM_ACTIVE_PATH, index=False)
                        st.session_state.custom_df = reg_df
                        first_store = sorted(reg_df["store_nbr"].unique().tolist(), key=str)[0]
                        first_family = sorted(reg_df["family"].unique().tolist(), key=str)[0]
                        st.session_state.sel_store = first_store
                        st.session_state.sel_family = first_family
                        st.session_state.sidebar_store_picker = first_store
                        st.session_state.sidebar_family_picker = first_family
                        st.success("Store data saved and activated across all dashboard screens!")
                        st.rerun()

            render_section_header(title="Regularized Merchant Dataset Preview")
            st.dataframe(reg_df.head(20), use_container_width=True)

        except Exception as e:
            st.error(f"Failed to process custom file: {e}")
    else:
        st.info("💡 **Ready for real data**: Export recent sales transactions from Square, Shopify, Lightspeed, or SAP and upload them directly.")


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 5: Sales Trends
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Sales Trends":
    render_top_bar(
        title="Sales Trends & Historical Volume",
        subtitle="Analyze historical demand patterns and upcoming multi-day probabilistic forecasts.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    series_df = df[(df["store_nbr"] == sel_store) & (df["family"] == sel_family)].sort_values("date")
    hist_view = series_df.tail(60)

    render_section_header(
        title=f"60-Day Observed Sales & 7-Day Forecast — Store {sel_store} · {sel_family}",
        subtitle="Historical daily unit volume paired with 80% prediction interval [Q10, Q90].",
        right_badge="60D + 7D",
    )

    fig_trends = go.Figure()
    fig_trends.add_trace(go.Scatter(
        x=hist_view["date"],
        y=hist_view["sales"],
        mode="lines",
        name="Observed Store Sales",
        line=dict(color=THEME["success"], width=2.4),
    ))
    fig_trends.add_trace(go.Scatter(
        x=pd.concat([fc_df["date"][:7], fc_df["date"][:7][::-1]]),
        y=pd.concat([fc_df["pred_q90"][:7], fc_df["pred_q10"][:7][::-1]]),
        fill="toself",
        fillcolor="rgba(59, 130, 246, 0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% Prediction Interval [Q10, Q90]",
        hoverinfo="skip",
    ))
    fig_trends.add_trace(go.Scatter(
        x=fc_df["date"][:7],
        y=fc_df["pred_q50"][:7],
        mode="lines+markers",
        name="Median Forecast (Q50)",
        line=dict(color=THEME["accent"], width=2.6),
        marker=dict(size=6, color=THEME["accent"]),
    ))

    style_plotly_figure(fig_trends, y_title="Units Sold", x_title="Date", height=400)
    st.plotly_chart(fig_trends, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 6: Settings & REST API Microservice
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.nav_page == "Settings & API Microservice":
    render_top_bar(
        title="Settings & REST API Integration",
        subtitle="Configure application settings and integrate with external ERP/POS systems via FastAPI.",
        store_nbr=sel_store,
        family=sel_family,
        status_text=inv_status_label,
        status_tone=inv_status_tone,
        horizon_days=prob_res.protection_horizon_H,
    )

    render_section_header(
        title="Target Store & Category Configuration",
        subtitle="Synchronize the active store and product family across all dashboard views.",
    )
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
            st.success("Target store and category updated!")
            st.rerun()

    render_section_header(
        title="Production REST API Microservice (api.py)",
        subtitle="FastAPI endpoints for real-time forecasting, probabilistic inventory, and PO automation.",
        right_badge="FastAPI",
    )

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
