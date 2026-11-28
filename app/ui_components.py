"""Reusable visual components for the Streamlit interface.

Keeping presentation here prevents the application entry point from becoming a
monolithic file. Status is always communicated with words as well as colour.
"""

from __future__ import annotations

from html import escape

import streamlit as st

_TONES = {"ready", "watch", "info", "error", "neutral"}
_BANNER_SYMBOLS = {"ready": "✓", "watch": "!", "info": "i", "error": "×", "neutral": "•"}

_GLOBAL_CSS = """
<style>
:root {
    --mhm-bg: #f4f7fb;
    --mhm-surface: #ffffff;
    --mhm-text: #142033;
    --mhm-muted: #516173;
    --mhm-border: #dfe6ef;
    --mhm-blue: #1d4ed8;
    --mhm-blue-soft: #eaf0ff;
    --mhm-green: #0f6b3c;
    --mhm-amber: #8a5a00;
    --mhm-orange: #b54708;
    --mhm-red: #b42318;
}
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
.stApp { background: var(--mhm-bg); color: var(--mhm-text); }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--mhm-border); }
[data-testid="stSidebar"] > div:first-child { padding: 1.4rem 1.1rem; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3, h4 { color: #0d1b2f; letter-spacing: -0.02em; }
p, li, label, .stMarkdown { color: var(--mhm-text); }
.mhm-eyebrow {
    color: #31527a; font-size: 0.78rem; font-weight: 700;
    letter-spacing: 0.11em; text-transform: uppercase; margin-bottom: 0.55rem;
}
.mhm-title-row { display: flex; align-items: center; gap: 0.9rem; flex-wrap: wrap; }
.mhm-page-title {
    color: #0d1b2f; font-size: clamp(1.75rem, 3vw, 2.3rem);
    font-weight: 750; line-height: 1.13; margin: 0;
}
.mhm-page-copy {
    color: var(--mhm-muted); font-size: 1.02rem; line-height: 1.65;
    max-width: 820px; margin: 0.65rem 0 1.4rem;
}
.mhm-brand { display: flex; align-items: center; gap: 0.75rem; }
.mhm-brand__mark {
    width: 42px; height: 42px; border-radius: 10px; background: var(--mhm-blue);
    color: #ffffff; display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem; font-weight: 800; letter-spacing: 0.04em;
}
.mhm-brand__name { color: #0d1b2f; font-weight: 750; font-size: 1.02rem; line-height: 1.2; }
.mhm-brand__kicker {
    color: #31527a; font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 0.09em; font-weight: 700; margin-top: 0.2rem;
}
.mhm-brand__copy { color: var(--mhm-muted); font-size: 0.9rem; line-height: 1.55; margin: 0.9rem 0 0.5rem; }
.mhm-brand__meta { color: #6b7b8c; font-size: 0.78rem; }
.mhm-badge {
    display: inline-flex; align-items: center; gap: 0.35rem;
    border-radius: 999px; padding: 0.2rem 0.58rem;
    font-size: 0.76rem; font-weight: 700; white-space: nowrap;
    border: 1px solid transparent;
}
.mhm-badge::before {
    content: ""; width: 0.42rem; height: 0.42rem;
    border-radius: 50%; background: currentColor;
}
.mhm-badge--ready { background: #e7f6ee; color: var(--mhm-green); border-color: #b7e4cb; }
.mhm-badge--watch { background: #fff6df; color: var(--mhm-amber); border-color: #efd99a; }
.mhm-badge--info { background: var(--mhm-blue-soft); color: #1e40af; border-color: #c7d7ff; }
.mhm-badge--error { background: #fdeceb; color: var(--mhm-red); border-color: #f4c7c3; }
.mhm-badge--neutral { background: #f1f4f8; color: #44546a; border-color: #d8e0ea; }
.mhm-card {
    background: var(--mhm-surface); border: 1px solid var(--mhm-border);
    border-left-width: 3px; border-radius: 12px; padding: 1rem 1.05rem;
    min-height: 148px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
.mhm-card--ready { border-left-color: #15803d; }
.mhm-card--watch { border-left-color: #b7791f; }
.mhm-card--info { border-left-color: #2563eb; }
.mhm-card--error { border-left-color: #b42318; }
.mhm-card--neutral { border-left-color: #94a3b8; }
.mhm-card__top { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.6rem; }
.mhm-card__title { color: #334155; font-size: 0.8rem; font-weight: 750; text-transform: uppercase; letter-spacing: 0.055em; }
.mhm-card__detail { color: var(--mhm-muted); font-size: 0.9rem; line-height: 1.55; margin: 0.7rem 0 0; }
.mhm-metric {
    background: var(--mhm-surface); border: 1px solid var(--mhm-border);
    border-radius: 12px; padding: 1rem 1.05rem; min-height: 124px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
.mhm-metric__label {
    color: #52657a; font-size: 0.77rem; font-weight: 750;
    text-transform: uppercase; letter-spacing: 0.055em;
}
.mhm-metric__value { color: #0d1b2f; font-size: 1.7rem; font-weight: 780; line-height: 1.2; margin: 0.38rem 0 0.2rem; }
.mhm-metric__detail { color: var(--mhm-muted); font-size: 0.82rem; line-height: 1.45; margin: 0; }
.mhm-banner {
    border: 1px solid var(--mhm-border); border-left-width: 4px;
    border-radius: 12px; padding: 1rem 1.1rem; margin: 0.2rem 0 1.55rem;
    background: var(--mhm-surface);
}
.mhm-banner--ready { border-left-color: #15803d; background: #f7fcf9; }
.mhm-banner--watch { border-left-color: #b7791f; background: #fffdf6; }
.mhm-banner--info { border-left-color: #2563eb; background: #f8faff; }
.mhm-banner--error { border-left-color: #b42318; background: #fff9f8; }
.mhm-banner--neutral { border-left-color: #94a3b8; }
.mhm-banner__title {
    display: flex; align-items: center; gap: 0.5rem;
    color: #0d1b2f; font-size: 0.98rem; font-weight: 750;
}
.mhm-banner__icon {
    width: 1.35rem; height: 1.35rem; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.78rem; font-weight: 800; background: #eef2f7; color: #334155;
}
.mhm-banner--ready .mhm-banner__icon { background: #e7f6ee; color: var(--mhm-green); }
.mhm-banner--watch .mhm-banner__icon { background: #fff6df; color: var(--mhm-amber); }
.mhm-banner--info .mhm-banner__icon { background: var(--mhm-blue-soft); color: #1e40af; }
.mhm-banner--error .mhm-banner__icon { background: #fdeceb; color: var(--mhm-red); }
.mhm-banner__body { color: var(--mhm-muted); font-size: 0.92rem; line-height: 1.6; margin: 0.35rem 0 0 1.85rem; }
.mhm-section-title { color: #0d1b2f; font-size: 1.18rem; font-weight: 750; margin: 0 0 0.2rem; }
.mhm-section-copy { color: var(--mhm-muted); font-size: 0.9rem; line-height: 1.55; margin: 0 0 0.85rem; }
.mhm-empty {
    border: 1px dashed #c9d5e3; border-radius: 12px; background: #fbfdff;
    padding: 1.4rem 1.2rem; margin-top: 0.4rem;
}
.mhm-empty__title { color: #0d1b2f; font-size: 0.98rem; font-weight: 750; margin: 0 0 0.25rem; }
.mhm-empty__copy { color: var(--mhm-muted); font-size: 0.9rem; line-height: 1.55; margin: 0; }
.mhm-footer {
    margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid var(--mhm-border);
    color: #64748b; font-size: 0.8rem; line-height: 1.6;
}
div.stButton > button {
    border-radius: 8px; border: 1px solid #c7d3e1; font-weight: 650;
    min-height: 2.5rem; background: #ffffff; color: #12325a;
}
div.stButton > button:hover { border-color: #1d4ed8; color: #1d4ed8; }
div.stButton > button:focus-visible,
input:focus, textarea:focus, [role="combobox"]:focus {
    outline: 3px solid #93c5fd !important; outline-offset: 2px !important;
    box-shadow: 0 0 0 1px #1d4ed8 !important;
}
[data-testid="stDataFrame"] { border: 1px solid var(--mhm-border); border-radius: 10px; }
.mhm-panel {
    background: var(--mhm-surface); border: 1px solid var(--mhm-border);
    border-radius: 12px; padding: 0.9rem 1.05rem; margin-bottom: 0.9rem;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
}
.mhm-panel__title {
    color: #0d1b2f; font-size: 0.88rem; font-weight: 750;
    text-transform: uppercase; letter-spacing: 0.06em; margin: 0 0 0.25rem;
}
.mhm-panel__sub { color: var(--mhm-muted); font-size: 0.84rem; margin: 0; }
.mhm-col-hint {
    color: #475569; font-size: 0.78rem; margin: -0.35rem 0 0.75rem;
    line-height: 1.4;
}
.mhm-col-tag {
    display: inline-block; background: #eef3fb; color: #1e40af;
    border: 1px solid #d5e2fa; border-radius: 6px; padding: 0.05rem 0.38rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.74rem; font-weight: 600;
}
.mhm-actions {
    background: var(--mhm-surface); border: 1px solid var(--mhm-border);
    border-radius: 12px; padding: 1rem 1.15rem; margin-top: 0.4rem;
}
.mhm-actions ul { margin: 0.4rem 0 0 1.1rem; padding: 0; }
.mhm-actions li { margin: 0.35rem 0; color: var(--mhm-text); font-size: 0.93rem; line-height: 1.5; }
div[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 0.42rem 0.65rem; border-radius: 8px; font-weight: 600;
}
@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.9rem; }
    [data-testid="column"] { min-width: 260px !important; flex: 1 1 260px !important; width: auto !important; }
    .block-container { padding-top: 1.5rem; }
}
</style>
"""


def _normalise_tone(tone: str) -> str:
    return tone if tone in _TONES else "neutral"


def inject_global_styles() -> None:
    """Apply the shared light industrial theme."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


def render_badge(label: str, tone: str = "neutral") -> None:
    """Render a text status badge; colour is never the only signal."""
    safe_tone = _normalise_tone(tone)
    st.markdown(
        f'<span class="mhm-badge mhm-badge--{safe_tone}">{escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_brand(product_name: str, tagline: str, version: str) -> None:
    st.markdown(
        f"""
        <div class="mhm-brand">
            <div class="mhm-brand__mark" aria-hidden="true">MH</div>
            <div>
                <div class="mhm-brand__name">{escape(product_name)}</div>
                <div class="mhm-brand__kicker">Maintenance intelligence</div>
            </div>
        </div>
        <p class="mhm-brand__copy">{escape(tagline)}</p>
        <div class="mhm-brand__meta">Version {escape(version)} · Local decision support</div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    description: str,
    *,
    eyebrow: str | None = None,
    status_label: str | None = None,
    status_tone: str = "info",
) -> None:
    eyebrow_html = f'<div class="mhm-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    badge_html = ""
    if status_label:
        tone = _normalise_tone(status_tone)
        badge_html = (
            f'<span class="mhm-badge mhm-badge--{tone}">{escape(status_label)}</span>'
        )
    st.markdown(
        f"""
        {eyebrow_html}
        <div class="mhm-title-row">
            <h1 class="mhm-page-title">{escape(title)}</h1>
            {badge_html}
        </div>
        <p class="mhm-page-copy">{escape(description)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, description: str | None = None) -> None:
    description_html = (
        f'<p class="mhm-section-copy">{escape(description)}</p>' if description else ""
    )
    st.markdown(
        f'<h2 class="mhm-section-title">{escape(title)}</h2>{description_html}',
        unsafe_allow_html=True,
    )


def render_status_card(title: str, status: str, detail: str, tone: str = "neutral") -> None:
    safe_tone = _normalise_tone(tone)
    st.markdown(
        f"""
        <div class="mhm-card mhm-card--{safe_tone}">
            <div class="mhm-card__top">
                <span class="mhm-card__title">{escape(title)}</span>
                <span class="mhm-badge mhm-badge--{safe_tone}">{escape(status)}</span>
            </div>
            <p class="mhm-card__detail">{escape(detail)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, detail: str | None = None) -> None:
    """Render a compact numeric summary card."""
    detail_html = f'<p class="mhm-metric__detail">{escape(detail)}</p>' if detail else ""
    st.markdown(
        f"""
        <div class="mhm-metric">
            <div class="mhm-metric__label">{escape(label)}</div>
            <div class="mhm-metric__value">{escape(value)}</div>
            {detail_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title: str, body: str, tone: str = "info") -> None:
    safe_tone = _normalise_tone(tone)
    symbol = _BANNER_SYMBOLS.get(safe_tone, "•")
    st.markdown(
        f"""
        <div class="mhm-banner mhm-banner--{safe_tone}">
            <div class="mhm-banner__title">
                <span class="mhm-banner__icon" aria-hidden="true">{symbol}</span>
                {escape(title)}
            </div>
            <p class="mhm-banner__body">{escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="mhm-empty">
            <p class="mhm-empty__title">{escape(title)}</p>
            <p class="mhm-empty__copy">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer(text: str) -> None:
    st.markdown(f'<div class="mhm-footer">{escape(text)}</div>', unsafe_allow_html=True)


def render_panel_header(title: str, subtitle: str) -> None:
    """Render a compact section panel header inside forms or columns."""
    st.markdown(
        f"""
        <div class="mhm-panel">
            <div class="mhm-panel__title">{escape(title)}</div>
            <p class="mhm-panel__sub">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_column_hint(column_name: str, detail: str) -> None:
    """Show the exact dataset column name and expected range under an input."""
    st.markdown(
        f'<div class="mhm-col-hint">Column: <span class="mhm-col-tag">{escape(column_name)}</span> · {escape(detail)}</div>',
        unsafe_allow_html=True,
    )


def render_action_list(title: str, items: tuple[str, ...] | list[str]) -> None:
    """Render recommended maintenance actions in a clean card."""
    bullets = "".join(f"<li>{escape(item)}</li>" for item in items)
    st.markdown(
        f"""
        <div class="mhm-actions">
            <div class="mhm-panel__title">{escape(title)}</div>
            <ul>{bullets}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
