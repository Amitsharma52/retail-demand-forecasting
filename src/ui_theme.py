"""
src/ui_theme.py — Centralized Enterprise SaaS Design System for StockWise AI.

Provides:
- Centralized color palette, typography, spacing, border radius, and shadow tokens
- Global Streamlit CSS injection (light enterprise SaaS theme)
- Reusable UI components: top navigation bar, equal-height KPI cards,
  status badges, recommendation banners, section headers, and Plotly styling.
"""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

# ══════════════════════════════════════════════════════════════════════════════
# Design Tokens
# ══════════════════════════════════════════════════════════════════════════════

THEME = {
    "bg_main": "#F5F7FA",
    "bg_content": "#FFFFFF",
    "bg_sidebar": "#F1F3F8",
    "primary": "#263B59",
    "secondary": "#64748B",
    "accent": "#3B82F6",
    "success": "#16A085",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "text_main": "#172033",
    "text_muted": "#718096",
    "border": "#E5EAF0",
    "radius_sm": "8px",
    "radius_md": "12px",
    "radius_lg": "16px",
    "shadow_sm": "0 1px 2px rgba(23, 32, 51, 0.04)",
    "shadow_md": "0 2px 6px rgba(23, 32, 51, 0.05)",
}

TONE_STYLES = {
    "primary": {"fg": "#263B59", "bg": "#EEF2F7", "border": "#D5DFEC"},
    "accent":  {"fg": "#2563EB", "bg": "#EFF6FF", "border": "#BFDBFE"},
    "success": {"fg": "#0F766E", "bg": "#E6F7F4", "border": "#B8EAE1"},
    "warning": {"fg": "#B45309", "bg": "#FEF3C7", "border": "#FDE68A"},
    "danger":  {"fg": "#DC2626", "bg": "#FEE2E2", "border": "#FECACA"},
    "muted":   {"fg": "#64748B", "bg": "#F1F5F9", "border": "#E2E8F0"},
}


# ══════════════════════════════════════════════════════════════════════════════
# Global Stylesheet Injection
# ══════════════════════════════════════════════════════════════════════════════

def inject_theme_css() -> None:
    """Inject centralized enterprise SaaS CSS into the Streamlit app."""
    t = THEME
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        /* ── Base App & Typography ─────────────────────────────────────────── */
        html, body, .stApp {{
            background-color: {t["bg_main"]} !important;
            color: {t["text_main"]} !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            font-size: 14px;
            -webkit-font-smoothing: antialiased;
        }}

        [data-testid="stIconMaterial"],
        .material-symbols-rounded {{
            font-family: 'Material Symbols Rounded' !important;
        }}

        .stApp p, .stApp label, .stApp div {{
            color: {t["text_main"]};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        .stApp span:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) {{
            color: {t["text_main"]};
        }}

        /* Force Light Streamlit Top Chrome */
        header[data-testid="stHeader"] {{
            background-color: {t["bg_main"]} !important;
            border-bottom: 1px solid {t["border"]} !important;
            height: 3rem !important;
        }}
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] a {{
            color: {t["primary"]} !important;
            fill: {t["primary"]} !important;
        }}

        /* Main container layout */
        .block-container {{
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1320px !important;
        }}

        /* ── Equal-height columns for KPI grids ────────────────────────────── */
        [data-testid="stHorizontalBlock"] {{
            align-items: stretch !important;
            gap: 1rem !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            display: flex !important;
            flex-direction: column !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="column"] > div,
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {{
            height: 100%;
        }}

        /* ── Sidebar Redesign ──────────────────────────────────────────────── */
        [data-testid="stSidebar"] {{
            background-color: {t["bg_sidebar"]} !important;
            border-right: 1px solid {t["border"]} !important;
            min-width: 265px !important;
            max-width: 280px !important;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {t["text_main"]};
        }}
        [data-testid="stSidebar"] hr {{
            border-color: {t["border"]} !important;
            margin: 0.85rem 0 !important;
        }}

        /* Hide sidebar collapse/expand arrow buttons & hover header completely */
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"],
        header[data-testid="stHeader"] [data-testid="stBaseButton-headerNoPadding"],
        [data-testid="stSidebar"] button[kind="headerNoPadding"],
        header[data-testid="stHeader"] button[kind="headerNoPadding"] {{
            display: none !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }}

        /* Sidebar Navigation Radio -> Clean SaaS Menu Items */
        [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] {{
            display: none !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] > div {{
            gap: 0.25rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {{
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            padding: 0.55rem 0.75rem !important;
            border-radius: {t["radius_sm"]} !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            color: {t["secondary"]} !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            transition: all 0.15s ease !important;
            cursor: pointer !important;
            margin: 0 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {{
            background-color: rgba(38, 59, 89, 0.06) !important;
            color: {t["primary"]} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {t["bg_content"]} !important;
            color: {t["accent"]} !important;
            font-weight: 600 !important;
            border: 1px solid {t["border"]} !important;
            box-shadow: {t["shadow_sm"]} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {t["accent"]} !important;
            font-weight: 600 !important;
        }}
        /* Hide radio circle dot for clean nav links */
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}

        /* Sidebar Selectboxes */
        [data-testid="stSidebar"] [data-testid="stSelectbox"] label p {{
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: {t["text_muted"]} !important;
            margin-bottom: 0.2rem !important;
        }}

        /* ── Brand Header ──────────────────────────────────────────────────── */
        .saas-brand {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.35rem 0.25rem 0.5rem 0.25rem;
        }}
        .saas-brand-logo {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background-color: {t["primary"]};
            color: #FFFFFF !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            font-weight: 700;
            flex-shrink: 0;
            box-shadow: {t["shadow_sm"]};
        }}
        .saas-brand-title {{
            font-size: 0.95rem;
            font-weight: 700;
            color: {t["text_main"]} !important;
            line-height: 1.2;
        }}
        .saas-brand-sub {{
            font-size: 0.72rem;
            color: {t["text_muted"]} !important;
            font-weight: 500;
            margin-top: 2px;
        }}
        .saas-sidebar-label {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["text_muted"]} !important;
            padding: 0 0.4rem;
            margin-bottom: 0.4rem;
        }}

        /* ── Top Navigation / Header Bar ───────────────────────────────────── */
        .saas-topbar {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_md"]};
            padding: 1rem 1.35rem;
            margin-bottom: 1.25rem;
            box-shadow: {t["shadow_sm"]};
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        .saas-topbar-left {{
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
            min-width: 240px;
        }}
        .saas-page-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {t["text_main"]} !important;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
        }}
        .saas-page-subtitle {{
            font-size: 0.875rem;
            color: {t["text_muted"]} !important;
            font-weight: 400;
            line-height: 1.4;
            margin: 0;
        }}
        .saas-topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            flex-wrap: wrap;
        }}
        .saas-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background-color: {t["bg_main"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_sm"]};
            padding: 0.4rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: {t["primary"]} !important;
            white-space: nowrap;
        }}
        .saas-profile-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_sm"]};
            padding: 0.3rem 0.7rem 0.3rem 0.35rem;
        }}
        .saas-avatar {{
            width: 28px;
            height: 28px;
            border-radius: 50%;
            background-color: {t["primary"]};
            color: #FFFFFF !important;
            font-size: 0.72rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .saas-profile-name {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {t["text_main"]} !important;
            line-height: 1.1;
        }}
        .saas-profile-role {{
            font-size: 0.68rem;
            color: {t["text_muted"]} !important;
            line-height: 1.1;
        }}

        /* ── KPI Cards ─────────────────────────────────────────────────────── */
        .saas-kpi-card {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_md"]};
            padding: 1.15rem 1.25rem;
            box-shadow: {t["shadow_sm"]};
            height: 100%;
            min-height: 136px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }}
        .saas-kpi-card:hover {{
            border-color: #CBD5E1;
            box-shadow: {t["shadow_md"]};
        }}
        .saas-kpi-top {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }}
        .saas-kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["text_muted"]} !important;
            line-height: 1.3;
        }}
        .saas-kpi-icon {{
            width: 34px;
            height: 34px;
            border-radius: 9px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            flex-shrink: 0;
        }}
        .saas-kpi-value {{
            font-size: 1.8rem;
            font-weight: 700;
            color: {t["text_main"]} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            margin: 0.15rem 0 0.45rem 0;
        }}
        .saas-kpi-unit {{
            font-size: 0.88rem;
            font-weight: 500;
            color: {t["text_muted"]} !important;
        }}
        .saas-kpi-footer {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            flex-wrap: wrap;
        }}
        .saas-kpi-sub {{
            font-size: 0.76rem;
            color: {t["text_muted"]} !important;
            line-height: 1.3;
        }}

        /* ── Status Badges / Pills ─────────────────────────────────────────── */
        .saas-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            line-height: 1.2;
            white-space: nowrap;
        }}

        /* ── Section & Content Cards ───────────────────────────────────────── */
        .saas-card {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_md"]};
            padding: 1.25rem 1.4rem;
            box-shadow: {t["shadow_sm"]};
            margin-bottom: 1rem;
        }}
        .saas-section-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 1.25rem 0 0.75rem 0;
        }}
        .saas-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {t["text_main"]} !important;
            letter-spacing: -0.01em;
            margin: 0;
        }}
        .saas-section-sub {{
            font-size: 0.82rem;
            color: {t["text_muted"]} !important;
            margin: 0.15rem 0 0 0;
        }}

        /* Recommendation / Decision Callout Card */
        .saas-advice-card {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-left: 4px solid {t["accent"]};
            border-radius: {t["radius_md"]};
            padding: 1.25rem 1.4rem;
            box-shadow: {t["shadow_sm"]};
            margin: 1rem 0;
        }}
        .saas-advice-eyebrow {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["text_muted"]} !important;
            margin-bottom: 0.35rem;
        }}
        .saas-advice-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {t["text_main"]} !important;
            margin-bottom: 0.35rem;
        }}
        .saas-advice-desc {{
            font-size: 0.88rem;
            color: {t["secondary"]} !important;
            line-height: 1.55;
        }}

        /* Context Strip */
        .saas-context-strip {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_sm"]};
            padding: 0.7rem 1.1rem;
            margin-bottom: 1.1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
            font-size: 0.84rem;
        }}

        /* ── Streamlit Native Inputs, Forms, Buttons & Tables ──────────────── */
        h1, h2, h3, h4, h5, h6 {{
            color: {t["text_main"]} !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em !important;
        }}

        /* Form & Expander Containers */
        [data-testid="stForm"],
        [data-testid="stExpander"] {{
            background-color: {t["bg_content"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: {t["radius_md"]} !important;
            box-shadow: {t["shadow_sm"]} !important;
        }}
        [data-testid="stForm"] {{
            padding: 1.25rem !important;
        }}

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {{
            min-height: 2.55rem !important;
            border-radius: {t["radius_sm"]} !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            padding: 0.45rem 1rem !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
            background-color: {t["primary"]} !important;
            border-color: {t["primary"]} !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {{
            background-color: #1D2E47 !important;
            border-color: #1D2E47 !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"] p,
        .stDownloadButton > button[kind="primary"] p,
        [data-testid="stFormSubmitButton"] > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {{
            background-color: {t["bg_content"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["primary"]} !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover {{
            background-color: {t["bg_main"]} !important;
            border-color: #CBD5E1 !important;
        }}

        /* Inputs & Selectboxes */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {{
            background-color: {t["bg_content"]} !important;
            border-color: {t["border"]} !important;
            border-radius: {t["radius_sm"]} !important;
        }}

        /* Tabs */
        [data-baseweb="tab-list"] {{
            gap: 0.5rem !important;
            border-bottom: 1px solid {t["border"]} !important;
        }}
        [data-baseweb="tab"] {{
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: {t["text_muted"]} !important;
            padding: 0.55rem 0.9rem !important;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{
            color: {t["accent"]} !important;
            border-bottom-color: {t["accent"]} !important;
        }}

        /* Dataframes & Markdown Tables */
        [data-testid="stDataFrame"] {{
            background-color: {t["bg_content"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: {t["radius_md"]} !important;
            overflow: hidden !important;
        }}
        .stMarkdown table {{
            width: 100%;
            border-collapse: collapse;
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_md"]};
            overflow: hidden;
            font-size: 0.86rem;
        }}
        .stMarkdown th {{
            background-color: {t["bg_main"]};
            color: {t["text_muted"]} !important;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 0.7rem 0.9rem;
            border-bottom: 1px solid {t["border"]};
            text-align: left;
        }}
        .stMarkdown td {{
            padding: 0.65rem 0.9rem;
            border-bottom: 1px solid {t["border"]};
            color: {t["text_main"]} !important;
        }}

        /* File Uploader */
        [data-testid="stFileUploader"] section {{
            background-color: {t["bg_content"]} !important;
            border: 1.5px dashed #CBD5E1 !important;
            border-radius: {t["radius_md"]} !important;
            padding: 1.5rem !important;
        }}

        /* Chart Container Wrapper */
        [data-testid="stPlotlyChart"] {{
            background-color: {t["bg_content"]};
            border: 1px solid {t["border"]};
            border-radius: {t["radius_md"]};
            padding: 0.85rem 1rem 0.4rem 1rem;
            box-shadow: {t["shadow_sm"]};
        }}

        /* ── Responsive Breakpoints ────────────────────────────────────────── */
        @media (max-width: 1024px) {{
            .block-container {{
                padding-left: 1.25rem !important;
                padding-right: 1.25rem !important;
            }}
            .saas-page-title {{
                font-size: 1.45rem;
            }}
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                padding-top: 1rem !important;
            }}
            .saas-topbar {{
                padding: 0.9rem 1rem;
            }}
            .saas-kpi-value {{
                font-size: 1.5rem;
            }}
            .saas-topbar-right {{
                width: 100%;
                justify-content: flex-start;
            }}
        }}
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Reusable UI Components
# ══════════════════════════════════════════════════════════════════════════════

def render_badge(text: str, tone: str = "primary") -> str:
    """Return HTML for a compact status pill badge."""
    style = TONE_STYLES.get(tone, TONE_STYLES["primary"])
    safe_text = html.escape(text)
    return (
        f'<span class="saas-badge" style="color:{style["fg"]}; '
        f'background-color:{style["bg"]}; border:1px solid {style["border"]};">'
        f'{safe_text}</span>'
    )


def render_top_bar(
    title: str,
    subtitle: str,
    store_nbr: int,
    family: str,
    status_text: str,
    status_tone: str = "success",
    horizon_days: int = 10,
) -> None:
    """Render the unified top navigation & workspace header bar."""
    status_badge = render_badge(status_text, tone=status_tone)
    st.markdown(f"""
    <div class="saas-topbar">
        <div class="saas-topbar-left">
            <h1 class="saas-page-title">{html.escape(title)}</h1>
            <p class="saas-page-subtitle">{html.escape(subtitle)}</p>
        </div>
        <div class="saas-topbar-right">
            <span class="saas-chip">🏬 Store {store_nbr} · {html.escape(str(family))}</span>
            <span class="saas-chip">⏱️ {horizon_days}D Horizon</span>
            {status_badge}
            <div class="saas-profile-chip">
                <div class="saas-avatar">SM</div>
                <div>
                    <div class="saas-profile-name">Store Manager</div>
                    <div class="saas-profile-role">Retail Ops</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    unit: str = "",
    subtitle: str = "",
    icon: str = "📊",
    tone: str = "accent",
    badge_text: Optional[str] = None,
    badge_tone: Optional[str] = None,
    value_color: Optional[str] = None,
) -> None:
    """Render an equal-height SaaS KPI card matching the reference layout."""
    icon_style = TONE_STYLES.get(tone, TONE_STYLES["accent"])
    val_style = f'color:{value_color} !important;' if value_color else ""
    unit_html = f' <span class="saas-kpi-unit">{html.escape(unit)}</span>' if unit else ""
    badge_html = render_badge(badge_text, tone=badge_tone or tone) if badge_text else ""

    st.markdown(f"""
    <div class="saas-kpi-card">
        <div class="saas-kpi-top">
            <div class="saas-kpi-label">{html.escape(label)}</div>
            <div class="saas-kpi-icon" style="background-color:{icon_style['bg']}; color:{icon_style['fg']};">
                {icon}
            </div>
        </div>
        <div class="saas-kpi-value" style="{val_style}">{html.escape(value)}{unit_html}</div>
        <div class="saas-kpi-footer">
            <span class="saas-kpi-sub">{html.escape(subtitle)}</span>
            {badge_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str = "", right_badge: Optional[str] = None) -> None:
    """Render a clean, consistently aligned section title with optional subtitle and badge."""
    badge_html = render_badge(right_badge, tone="muted") if right_badge else ""
    sub_html = f'<p class="saas-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(f"""
    <div class="saas-section-header">
        <div>
            <h2 class="saas-section-title">{html.escape(title)}</h2>
            {sub_html}
        </div>
        <div>{badge_html}</div>
    </div>
    """, unsafe_allow_html=True)


def style_plotly_figure(
    fig: go.Figure,
    y_title: str = "Units",
    x_title: str = "",
    height: int = 350,
) -> go.Figure:
    """Apply consistent enterprise SaaS styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor=THEME["bg_content"],
        plot_bgcolor=THEME["bg_content"],
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            size=12,
            color=THEME["text_muted"],
        ),
        margin=dict(l=12, r=12, t=28, b=12),
        height=height,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=THEME["primary"],
            font_size=12,
            font_color="#FFFFFF",
        ),
        xaxis=dict(
            title=x_title if x_title else None,
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor=THEME["border"],
            zeroline=False,
            tickfont=dict(color=THEME["text_muted"], size=11),
        ),
        yaxis=dict(
            title=y_title,
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor=THEME["border"],
            zeroline=False,
            tickfont=dict(color=THEME["text_muted"], size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12, color=THEME["text_main"]),
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    return fig
