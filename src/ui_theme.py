"""Navy Blue Professional 3-Pane Studio CSS Theme with Fixed Viewport & Internal Scroll."""

from __future__ import annotations

import streamlit as st


THEME_CSS = """
<style>
    /* Global Light Studio Canvas */
    html, body {
        background-color: #F3F6FA;
        color: #1E2D40;
        font-family: "IBM Plex Sans", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F3F6FA;
        color: #1E2D40;
        font-family: "IBM Plex Sans", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Lock Entire App Viewport on Desktop/Tablet — Only Panes Scroll Internally */
    @media (min-width: 640px) {
        html,
        body,
        .stApp,
        [data-testid="stAppViewContainer"],
        section[data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {
            height: 100vh !important;
            max-height: 100vh !important;
            overflow: hidden !important;
        }
    }

    /* Hide Streamlit Default Top Chrome & Sidebar Completely */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    section[data-testid="stSidebar"],
    div[data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Full-Width Compact Studio Container */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 0.55rem !important;
        padding-bottom: 0.55rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        max-width: 100% !important;
    }

    /* Navy Blue Top Studio Bar (key="studio_top_bar") */
    .st-key-studio_top_bar,
    .st-key-studio_top_bar > div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(90deg, #162E50 0%, #1F406E 100%) !important;
        border: 1px solid #132744 !important;
        border-radius: 8px !important;
        padding: 0.42rem 16px 0.42rem 0.85rem !important;
        box-shadow: 0 2px 8px rgba(19, 39, 68, 0.16) !important;
    }

    .st-key-studio_top_bar h1 {
        color: #FFFFFF !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
        letter-spacing: -0.01em;
    }

    /* Scoped Top-Right Round White Download Icon Button (key="header_controls") */
    .st-key-header_controls {
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
    }

    .st-key-header_controls [data-testid="stButton"],
    .st-key-header_controls [data-testid="stDownloadButton"],
    .st-key-header_controls [data-testid="stTooltipHoverTarget"] {
        width: auto !important;
        display: inline-flex !important;
        justify-content: flex-end !important;
    }

    .st-key-header_controls button {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        color: #1B365D !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 50% !important;
        width: 40px !important;
        min-width: 40px !important;
        max-width: 40px !important;
        height: 40px !important;
        min-height: 40px !important;
        max-height: 40px !important;
        padding: 0 !important;
        box-shadow: none !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    .st-key-header_controls button:hover:not(:disabled) {
        background: #E8F1FC !important;
        background-color: #E8F1FC !important;
        color: #1B365D !important;
        border-color: #9FBCE0 !important;
    }

    .st-key-header_controls button:focus:not(:disabled),
    .st-key-header_controls button:focus-visible:not(:disabled),
    .st-key-header_controls button:active:not(:disabled) {
        background: #DCE9F9 !important;
        background-color: #DCE9F9 !important;
        color: #1B365D !important;
        border-color: #9FBCE0 !important;
        box-shadow: none !important;
    }

    .st-key-header_controls button:disabled {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        color: #64748B !important;
        border: 1px solid #CBD5E1 !important;
        opacity: 0.85 !important;
        cursor: not-allowed !important;
    }

    .st-key-header_controls button svg,
    .st-key-header_controls button [data-testid="stIconMaterial"] {
        color: inherit !important;
        fill: currentColor !important;
        margin: 0 !important;
    }

    /* Headings */
    h2, h3 {
        color: #1B365D !important;
        font-weight: 600 !important;
    }

    h3 {
        font-size: 0.96rem !important;
        margin-bottom: 0.25rem !important;
    }

    /* Studio Panel Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #D9E2EC !important;
        border-radius: 8px !important;
        box-shadow: 0 1px 4px rgba(27, 54, 93, 0.06);
    }

    /* Equal-Height 3-Pane Flexbox Layout with Internal Scrolling Only */
    @media (min-width: 640px) {
        .st-key-left_pane_card,
        .st-key-center_pane_card,
        .st-key-right_pane_card {
            flex: 0 0 calc(100vh - 96px) !important;
            min-height: calc(100vh - 96px) !important;
            height: calc(100vh - 96px) !important;
            max-height: calc(100vh - 96px) !important;
            overflow: hidden !important;
            display: flex !important;
            flex-direction: column !important;
        }

        .st-key-left_pane_scroll {
            flex: 1 1 auto !important;
            min-height: 0 !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            padding-right: 0.25rem;
        }

        /* Keep non-tab items fixed size inside center & right panes */
        .st-key-center_pane_card > div:not([data-testid="stTabs"]),
        .st-key-right_pane_card > div:not([data-testid="stTabs"]) {
            flex: 0 0 auto !important;
        }

        /* Make st.tabs and its BaseWeb Root fill remaining card height and scroll ONLY inside tab-panel */
        .st-key-center_pane_card > div[data-testid="stTabs"],
        .st-key-right_pane_card > div[data-testid="stTabs"] {
            flex: 1 1 auto !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }

        .st-key-center_pane_card > div[data-testid="stTabs"] > div,
        .st-key-right_pane_card > div[data-testid="stTabs"] > div {
            flex: 1 1 auto !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
            overflow: hidden !important;
        }

        .st-key-center_pane_card > div[data-testid="stTabs"] > div > div:not([data-baseweb="tab-panel"]),
        .st-key-right_pane_card > div[data-testid="stTabs"] > div > div:not([data-baseweb="tab-panel"]) {
            flex: 0 0 auto !important;
        }

        .st-key-center_pane_card div[data-baseweb="tab-panel"],
        .st-key-right_pane_card div[data-baseweb="tab-panel"] {
            flex: 1 1 auto !important;
            min-height: 0 !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            padding-right: 0.35rem !important;
        }
    }

    /* Compact Divider & Spacing inside Right Config Pane */
    .st-key-right_pane_card hr {
        margin: 0.4rem 0 !important;
    }

    /* Subtle Custom Scrollbars inside Panes */
    .st-key-left_pane_scroll::-webkit-scrollbar,
    .st-key-center_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar,
    .st-key-right_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }

    .st-key-left_pane_scroll::-webkit-scrollbar-track,
    .st-key-center_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-track,
    .st-key-right_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-track {
        background: #F1F5F9;
        border-radius: 4px;
    }

    .st-key-left_pane_scroll::-webkit-scrollbar-thumb,
    .st-key-center_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-thumb,
    .st-key-right_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-thumb {
        background: #CBD5E1;
        border-radius: 4px;
    }

    .st-key-left_pane_scroll::-webkit-scrollbar-thumb:hover,
    .st-key-center_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-thumb:hover,
    .st-key-right_pane_card div[data-baseweb="tab-panel"]::-webkit-scrollbar-thumb:hover {
        background: #94A3B8;
    }

    /* Single-Row Horizontal Tab Bar */
    div[data-baseweb="tab-list"] {
        background-color: #FFFFFF;
        border-bottom: 1px solid #D9E2EC;
        gap: 0.25rem;
        padding: 0.05rem 0.15rem 0 0.15rem;
        margin-bottom: 0.6rem;
        flex-wrap: nowrap !important;
        overflow-x: auto;
        width: 100%;
    }

    .st-key-center_pane_card div[data-baseweb="tab-list"],
    .st-key-right_pane_card div[data-baseweb="tab-list"] {
        display: flex !important;
        width: 100% !important;
        gap: 0.25rem !important;
    }

    .st-key-center_pane_card button[data-baseweb="tab"],
    .st-key-right_pane_card button[data-baseweb="tab"] {
        flex: 1 1 0 !important;
        justify-content: center !important;
        text-align: center !important;
    }

    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #5C6F84 !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 0.4rem 0.7rem !important;
        border: none !important;
        white-space: nowrap !important;
    }

    button[data-baseweb="tab"]:hover {
        background-color: #EEF3F9 !important;
        color: #1B365D !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #E8EFF8 !important;
        color: #1B365D !important;
        border-bottom: 2.5px solid #1B365D !important;
    }

    div[data-baseweb="tab-highlight"],
    div[data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #F7F9FC;
        border: 1px solid #D9E2EC;
        border-top: 3px solid #1B365D;
        border-radius: 6px;
        padding: 0.55rem 0.75rem;
    }

    div[data-testid="stMetricLabel"] p {
        color: #5C6F84 !important;
        font-size: 0.71rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    div[data-testid="stMetricValue"] {
        color: #1B365D !important;
        font-size: 1.12rem !important;
        font-weight: 700 !important;
    }

    /* Navy Primary & Secondary Buttons */
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background-color: #1B365D !important;
        border: 1px solid #132744 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 6px !important;
    }

    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {
        background-color: #254A7C !important;
        border-color: #1B365D !important;
    }

    .stButton > button[kind="secondary"],
    .stDownloadButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #1B365D !important;
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 0.25rem 0.55rem !important;
        font-size: 0.78rem !important;
    }

    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button[kind="secondary"]:hover {
        background-color: #E8EFF8 !important;
        border-color: #1B365D !important;
        color: #1B365D !important;
    }

    /* Input Fields & Searchable Dropdowns */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-color: #D9E2EC;
        border-radius: 6px;
        background-color: #FFFFFF;
        font-size: 0.85rem;
    }

    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: #1B365D !important;
        box-shadow: 0 0 0 1px #1B365D !important;
    }

    /* Clean Uploader Dropzone & Uploaded File Chip */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F7F9FC;
        border: 1.5px dashed #9FB3C8;
        border-radius: 8px;
        padding: 0.9rem 0.75rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }

    section[data-testid="stFileUploaderDropzone"]:hover {
        background-color: #EEF4FB;
        border-color: #1B365D;
    }

    [data-testid="stFileUploaderFile"] {
        background-color: #F0F5FB;
        border: 1px solid #C9D8EA;
        border-radius: 6px;
        padding: 0.35rem 0.5rem;
        margin-top: 0.45rem;
    }

    /* Secondary Text */
    .stCaption, [data-testid="stCaptionContainer"] p {
        color: #5C6F84 !important;
        font-size: 0.78rem !important;
    }
</style>
"""


def inject_theme() -> None:
    """Inject the Navy Blue 3-pane studio CSS into the Streamlit app."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
