"""Smart Marketplace Search and Real-Time Analytics System (26CS5206E)."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from smsrtas.models import load_products
from smsrtas.ui.module1_2_view import render_module1_tab, render_module2_tab
from smsrtas.ui.modules3_6_view import (
    render_milestones_tab,
    render_module3_tab,
    render_module4_tab,
    render_module5_tab,
)
from smsrtas.ui.search_view import render_search_tab

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="Smart Marketplace Search & Analytics (26CS5206E)",
    page_icon="🛒",
    layout="wide",
)

st.title("Smart Marketplace Search & Real-Time Analytics System")
st.caption("26CS5206E Algorithm Engineering for Data Systems | Modules 1–6 Integrated Prototype")

size = st.sidebar.selectbox("Catalogue Size", [20, 1000], index=1)
catalogue_path = DATA_DIR / f"products_{size}.csv"
if not catalogue_path.exists():
    st.error("Catalogue not found. Run `python3 scripts/generate_data.py` first.")
    st.stop()

products = load_products(catalogue_path)
st.sidebar.metric("Loaded Products", len(products))
st.sidebar.markdown(
    "**Personas**\n"
    "- Customer: filtered hybrid search\n"
    "- Manager: duplicate review & versioned stock\n"
    "- Analyst: range totals, sketches & streaming drift"
)

(
    tab_search,
    tab_m1,
    tab_m2,
    tab_m3,
    tab_m4,
    tab_m5,
    tab_milestones,
) = st.tabs([
    "Search & Hybrid RRF (M6)",
    "Baseline & Hardware (M1)",
    "Exact Structures (M2)",
    "Probabilistic & Duplicates (M3)",
    "Vector Search & ANN (M4)",
    "Streaming & Drift (M5)",
    "Milestones & Artifacts (L01–L36)",
])

with tab_search:
    render_search_tab(products, catalogue_version=1)

with tab_m1:
    render_module1_tab()

with tab_m2:
    render_module2_tab(products)

with tab_m3:
    render_module3_tab(products)

with tab_m4:
    render_module4_tab(products)

with tab_m5:
    render_module5_tab()

with tab_milestones:
    render_milestones_tab()

st.divider()
st.caption("Smart Marketplace Search & Real-Time Analytics System | Python · Streamlit · 26CS5206E")
