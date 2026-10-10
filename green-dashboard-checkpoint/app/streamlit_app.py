"""Run from the repository root: streamlit run app/streamlit_app.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app import api_client as api
from app.formatting import NA, outcome_window, uk_date
from app.labels import DISCLAIMER, PRODUCTS
from app.style import apply_style, badge, footer
from app.views.customer import render as render_customer


def _choose_customer():
    selected = st.session_state.get("customer_pick")
    if selected:
        st.session_state["customer_id"] = selected


def sidebar():
    with st.sidebar:
        st.header("Dashboard controls")
        if st.button("Refresh API data", use_container_width=True):
            api.clear_cache()
        try:
            with st.spinner("Checking the API…"):
                health = api.health()
        except api.APIError as exc:
            st.error(str(exc))
            return None
        if health.get("status") != "ok":
            st.error("Backend not ready. " + str(health.get("hint") or health.get("error") or "Check the backend terminal for rebuild instructions."))
            return None
        badge("Connected", "RECOMMENDED")
        st.caption("Data cutoff: " + uk_date(health.get("data_cutoff")))
        st.caption("Take-up window: " + outcome_window(health.get("outcome_window")))
        st.caption("Take-up means adopting the product during this window.")
        with st.expander("Model versions"):
            versions = health.get("model_versions") or {}
            for product, name in PRODUCTS.items():
                st.caption(f"{name}: {versions.get(product) or NA}")

        st.subheader("Choose a customer")
        st.session_state.setdefault("customer_id", "C23268")
        st.text_input("Customer ID", key="customer_id", help="Type an ID and press Enter. IDs are case-insensitive.")
        split = st.selectbox("Customer list split", ["all", "train", "val", "test"], format_func=lambda value: {
            "all": "All customers", "train": "Training", "val": "Validation", "test": "Test",
        }[value])
        try:
            result = api.customers(None if split == "all" else split)
            customer_ids = [row["customer_id"] for row in result.get("customers") or [] if row.get("customer_id")]
            options = [None] + customer_ids
            if st.session_state.get("customer_pick") not in options:
                st.session_state["customer_pick"] = None
            st.selectbox("First 50 customer IDs", options, key="customer_pick", on_change=_choose_customer,
                         format_func=lambda value: value or "Choose from the list")
            st.caption("The split filters this list. A typed ID can come from any split.")
        except api.APIError as exc:
            st.error(str(exc))
            return None
        use_llm = st.toggle("Use AI wording (Gemini)", value=False)
        if health.get("llm_key_present") is False:
            st.caption("AI key not set: standard wording is used")
        st.caption("Responses are cached for up to five minutes. Use Refresh API data after rebuilding the backend.")
        return st.session_state["customer_id"].strip().upper(), use_llm


def main():
    st.set_page_config(page_title="Green Customer Insights", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")
    apply_style()
    st.title("Green Customer Insights")
    st.write("Prototype for the Lloyds Banking Group challenge · Megathon X")
    st.caption(DISCLAIMER)
    selection = sidebar()
    customer_tab, business_tab, stress_tab = st.tabs(["Customer view", "Business dashboard", "Stress tests"])
    if selection is not None:
        with customer_tab:
            try:
                render_customer(*selection)
            except api.APIError as exc:
                st.error(str(exc))
    with business_tab:
        st.info("Business dashboard will be added after the Customer view checkpoint.")
    with stress_tab:
        st.info("Stress tests will be added after the Business dashboard checkpoint.")
    footer(DISCLAIMER)


if __name__ == "__main__":
    main()
