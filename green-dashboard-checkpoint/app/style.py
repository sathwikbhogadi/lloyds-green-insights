"""Shared colour tokens, Plotly template and a small presentation-only CSS layer."""
from html import escape

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

GREEN = "#00864F"
INK = "#231F20"
GREY = "#6D6E70"
WHITE = "#FFFFFF"
SURFACE = "#F5F6F5"
BORDER = "#E1E3E1"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
RED = "#B42318"
FONT = '"Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif'
STATUS_COLOURS = {
    "RECOMMENDED": GREEN, "REVIEW": GREY, "INSUFFICIENT_DATA": AMBER,
    "NOT_RECOMMENDED": GREY, "RULED_OUT": GREY, "UNKNOWN": GREY,
}


def apply_style():
    pio.templates["green_insights"] = go.layout.Template(layout={
        "font": {"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "size": 15, "color": INK},
        "paper_bgcolor": WHITE, "plot_bgcolor": WHITE, "colorway": [GREEN, GREY, BORDER],
        "xaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "automargin": True},
        "yaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "automargin": True},
        "margin": {"l": 12, "r": 12, "t": 20, "b": 20},
    })
    st.markdown(f"""<style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    h1, h2, h3, p, label, input, button {{font-family: {FONT}; line-height: 1.55;}}
    .block-container {{max-width: 1240px; padding-top: 2rem;}}
    [data-testid="stSidebar"] {{background: {SURFACE};}}
    [data-testid="stVerticalBlockBorderWrapper"] > div {{border-radius: 8px; border-color: {BORDER};}}
    [data-testid="stMetric"] {{background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 12px;}}
    [data-testid="stMetricValue"] {{color: {GREEN};}}
    [data-testid="stCaptionContainer"] {{color: {GREY};}}
    [data-testid="stTable"] table {{width: 100%; table-layout: fixed;}}
    [data-testid="stTable"] th, [data-testid="stTable"] td {{overflow-wrap: anywhere; white-space: normal;}}
    [data-baseweb="tab-highlight"] {{background-color: {GREEN};}}
    button[kind="primary"] {{background: {GREEN}; color: {WHITE}; border-color: {GREEN};}}
    button:focus-visible, input:focus-visible, [role="tab"]:focus-visible {{outline: 3px solid {INK}; outline-offset: 3px;}}
    .gci-badge {{display: inline-block; border-radius: 8px; padding: 3px 10px; font-size: 0.9rem; font-weight: 600;}}
    .gci-note {{background: {AMBER_BG}; color: {AMBER}; border-radius: 8px; padding: 10px 14px; margin: 8px 0; overflow-wrap: anywhere;}}
    .gci-footer {{color: {GREY}; font-size: 0.9rem; border-top: 1px solid {BORDER}; padding: 12px 0;}}
    </style>""", unsafe_allow_html=True)


def badge(text, status="UNKNOWN"):
    colour = STATUS_COLOURS.get(status, GREY)
    if status == "RECOMMENDED":
        foreground, background = WHITE, GREEN
    elif status == "INSUFFICIENT_DATA":
        foreground, background = AMBER, AMBER_BG
    else:
        foreground, background = colour, WHITE
    st.markdown(f'<span class="gci-badge" style="color:{foreground};background:{background};border:1px solid {colour}">{escape(text)}</span>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="gci-note">{escape(str(text))}</div>', unsafe_allow_html=True)


def footer(text):
    st.markdown(f'<div class="gci-footer">{escape(text)}</div>', unsafe_allow_html=True)
