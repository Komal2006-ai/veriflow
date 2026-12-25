"""
VeriFlow: Streamlit app
Pages: Home, Ask & Verify, Paste & Verify, Benchmark
"""
import glob
import html
import os
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from benchmark import hall_of_fails
from pipeline import GEMINI_MODEL, ask_model, verify_text

st.set_page_config(page_title="VeriFlow", page_icon="🛡️", layout="wide")

LANG_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "hing": "Hinglish"}
LANG_ORDER = ["en", "hi", "mr", "hing"]
LABELS = {"supported": "Verified", "contradicted": "Incorrect", "insufficient": "Uncertain"}
REFERENCE_HINTS = (
    ".gov", ".nic.in", ".edu", ".ac.in", "wikipedia.org", "britannica.com",
    "who.int", "un.org", "nasa.gov", "isro.gov.in", "rbi.org.in", "sebi.gov.in",
)
PAGES = ["Home", "Ask & Verify", "Paste & Verify", "Benchmark"]
PAGE_ICONS = {"Home": "🏠", "Ask & Verify": "💬", "Paste & Verify": "📋", "Benchmark": "📊"}

CSS = """
<style>
[data-testid="stSidebar"] {background: #0f2447;}
[data-testid="stSidebar"] * {color: #e8eefc !important;}
.brand {font-size: 1.7rem; font-weight: 800; margin-bottom: 0.1rem;}
.tagline {font-size: 0.8rem; opacity: 0.8;}
.hero-title {font-size: 2.6rem; font-weight: 800; color: #0f2447; margin: 0 0 0.3rem 0;}
.hero-title span {color: #0f9d58;}
.hero-sub {color: #475569; font-size: 1.05rem; margin-bottom: 1.2rem;}
.stat-card {border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px; background: #ffffff;}
.stat-big {font-size: 1.5rem; font-weight: 700; color: #0f2447;}
.stat-small {color: #64748b; font-size: 0.85rem;}
.badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 8px;}
.b-supported {background: #dcfce7; color: #166534;}
.b-contradicted {background: #fee2e2; color: #991b1b;}
.b-insufficient {background: #fef3c7; color: #92400e;}
.claim-text {font-weight: 600; color: #0f172a;}
.ring {width: 150px; height: 150px; border-radius: 50%; display: flex; align-items: center; justify-content: center;}
.ring-inner {width: 116px; height: 116px; border-radius: 50%; background: #ffffff; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;}
.ring-inner b {font-size: 1.7rem; color: #0f172a;}
.ring-inner span {font-size: 0.72rem; color: #64748b;}
.lang-card {border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px; background: #ffffff;}
.lang-pct {font-size: 2rem; font-weight: 800;}
.lang-name {font-weight: 600; color: #0f172a;}
.lang-sub {font-size: 0.8rem; color: #64748b;}
.bar-wrap {background: #e5e7eb; border-radius: 999px; height: 12px; width: 100%;}
.bar {height: 12px; border-radius: 999px;}
.bar-row {display: flex; align-items: center; gap: 12px; margin-bottom: 10px; color: #0f172a;}
.bar-label {width: 90px; font-weight: 600;}
.bar-val {width: 60px; text-align: right;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- helpers ----------------
def source_type(url):
    host = urlparse(url).netloc.lower()
    if any(h in host for h in REFERENCE_HINTS):
        return "Official / reference source"
    return "Other source"


def pct_color(p):
    return "#16a34a" if p >= 90 else "#d97706" if p >= 70 else "#dc2626"


def counts(results):
    return {k: sum(1 for r in results if r["verdict"] == k) for k in LABELS}


def build_report(answer, results):
    lines = ["VeriFlow verification report", "", "Answer checked:", answer, ""]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. [{LABELS[r['verdict']]}] {r['claim']}")
        lines.append(f"   Reason: {r['reason']}")
        if r["correction"]:
            lines.append(f"   Correct answer: {r['correction']}")
        if r["evidence_quote"]:
            lines.append(f"   Evidence: {r['evidence_quote']}")
        if r["source_url"]:
            lines.append(f"   Source: {r['source_url']}")
        lines.append("")
    return "\n".join(lines)


def show_report(answer, results, key):
    if not results:
        st.warning("No checkable factual claims were found in this answer.")
        return

    c = counts(results)
    n = len(results)
    s = c["supported"]
    share = s / n
    if c["contradicted"] == 0 and share < 0.5:
        overall, note = "Could not confirm", "Reliable evidence was not found for most claims. Check the sources by hand."
    elif share >= 0.8:
        overall, note = "Mostly accurate", "Most claims are supported by evidence."
    elif share >= 0.5:
        overall, note = "Mixed accuracy", "Some claims are not supported. Check the details below."
    else:
        overall, note = "Mostly unreliable", "Most claims are not supported by evidence."

    st.caption("Rule: share of claims supported by evidence (80%+ mostly accurate, 50-79% mixed, below 50% mostly unreliable). If no claim was disproved, the label is 'Could not confirm'.")
    col1, col2, col3 = st.columns([1.1, 1, 1.4])
    with col1:
        deg = int(share * 360)
        st.markdown(
            f'<div class="ring" style="background: conic-gradient(#16a34a {deg}deg, #e5e7eb {deg}deg);">'
            f'<div class="ring-inner"><b>{s} / {n}</b><span>Claims verified</span></div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"✅ **Verified claims:** {c['supported']}\n\n"
            f"❌ **Incorrect claims:** {c['contradicted']}\n\n"
            f"⚠️ **Uncertain claims:** {c['insufficient']}"
        )
    with col3:
        st.markdown(f"### {overall}")
        st.write(note)
        st.caption("Rule: share of claims supported by evidence (80%+ mostly accurate, 50-79% mixed, below 50% mostly unreliable).")

    st.download_button(
        "⬇️ Download report", build_report(answer, results),
        file_name="veriflow_report.txt", key=f"dl_{key}",
    )

    st.subheader("Claim-wise breakdown")
    for r in results:
        with st.container(border=True):
            st.markdown(
                f'<span class="badge b-{r["verdict"]}">{LABELS[r["verdict"]]}</span>'
                f'<span class="claim-text">{html.escape(r["claim"])}</span>',
                unsafe_allow_html=True,
            )
            if r["reason"]:
                st.caption(r["reason"])
            if r["correction"]:
                st.success(f"Correct answer: {r['correction']}")
            with st.expander("View evidence"):
                if r["evidence_quote"]:
                    st.markdown(f"> {r['evidence_quote']}")
                if r["source_url"]:
                    st.markdown(
                        f"[{r['source_title'] or r['source_url']}]({r['source_url']}) "
                        f"· {source_type(r['source_url'])}"
                    )
                if not r["evidence_quote"] and not r["source_url"]:
                    st.write("No usable evidence was found for this claim.")
    st.caption("Sources are found by web search. Always open the links to check them.")


def go(page):
    st.session_state["page"] = page


# ---------------- pages ----------------
def page_home():
    st.markdown(
        '<p class="hero-title">Don\'t just trust AI. <span>Verify it.</span></p>'
        '<p class="hero-sub">Check AI-generated answers for factual accuracy across '
        "English, Hindi, Marathi and Hinglish.</p>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="stat-card"><div class="stat-big">4</div><div class="stat-small">Languages</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="stat-card"><div class="stat-big">Verify</div><div class="stat-small">Claim by claim, with evidence</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="stat-card"><div class="stat-big">Benchmark</div><div class="stat-small">Measured accuracy per language</div></div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("Choose your verification method")
    with st.container(border=True):
        st.markdown("**💬 Ask & Verify**")
        st.caption("Type a question. We get the AI's answer and verify it.")
        st.button("Open Ask & Verify", on_click=go, args=("Ask & Verify",), key="home_ask")
    with st.container(border=True):
        st.markdown("**📋 Paste & Verify**")
        st.caption("Paste an answer generated by another AI tool and check it.")
        st.button("Open Paste & Verify", on_click=go, args=("Paste & Verify",), key="home_paste")
    st.caption("Built for transparent, evidence-based AI verification.")


def page_ask():
    st.header("💬 Ask & Verify")
    st.caption("Type a question in English, Hindi, Marathi or Hinglish. We get an AI answer, then verify it.")
    q = st.text_area("Your question", height=100, key="ask_q", placeholder="Enter your question here...")
    if st.button("✨ Get answer & verify", type="primary", key="ask_btn"):
        if not q.strip():
            st.warning("Please type a question.")
        else:
            st.session_state.pop("ask_out", None)
            with st.spinner("Getting the AI's answer..."):
                answer = ask_model(q.strip())
            if not answer:
                st.error("No answer came back. Check the terminal for the error line, then try again.")
            else:
                with st.spinner("Checking each claim against independent evidence (30-60 seconds)..."):
                    results = verify_text(answer)
                st.session_state["ask_out"] = {"answer": answer, "results": results}

    out = st.session_state.get("ask_out")
    if out:
        st.subheader("AI's answer")
        st.write(out["answer"])
        show_report(out["answer"], out["results"], "ask")


def _clear_paste():
    st.session_state["paste_a"] = ""
    st.session_state.pop("paste_out", None)


def page_paste():
    st.header("📋 Paste & Verify")
    st.caption("Paste an answer from ChatGPT, Gemini or any AI tool. Claims will be checked against available evidence.")
    pasted = st.text_area("AI answer to check", height=200, key="paste_a", placeholder="Paste the answer here...")
    st.caption(f"{len(pasted)} characters · Supported: English, Hindi, Marathi, Hinglish")
    b1, b2, _ = st.columns([1.2, 0.6, 3])
    verify = b1.button("🛡️ Verify this answer", type="primary", key="paste_btn")
    b2.button("Clear", on_click=_clear_paste, key="paste_clear")
    if verify:
        if not pasted.strip():
            st.warning("Please paste an answer first.")
        else:
            st.session_state.pop("paste_out", None)
            with st.spinner("Checking each claim against independent evidence (30-60 seconds)..."):
                results = verify_text(pasted.strip())
            st.session_state["paste_out"] = {"answer": pasted.strip(), "results": results}

    out = st.session_state.get("paste_out")
    if out:
        show_report(out["answer"], out["results"], "paste")


def page_benchmark():
    st.header("📊 Benchmark results")
    st.caption("How accurately a model answers the same factual questions in each language.")

    files = sorted(glob.glob(os.path.join("results", "benchmark_*.csv")))
    if not files:
        st.info("No benchmark results yet. Run `python benchmark.py` first.")
        return

    names = [os.path.basename(f)[len("benchmark_"):-len(".csv")] for f in files]
    default = names.index(GEMINI_MODEL) if GEMINI_MODEL in names else 0
    model = st.selectbox("Model", names, index=default)

    data = pd.read_csv(os.path.join("results", f"benchmark_{model}.csv"), encoding="utf-8-sig").fillna("")
    scored = data[data["grade"].isin(["correct", "incorrect", "no_answer"])].copy()
    if scored.empty:
        st.warning("This results file has no graded answers yet.")
        return
    scored["is_correct"] = scored["grade"] == "correct"

    present = set(scored["lang"])
    langs = [l for l in LANG_ORDER if l in present] + sorted(present - set(LANG_ORDER))
    stats = {}
    for l in langs:
        sub = scored[scored["lang"] == l]
        stats[l] = (int(sub["is_correct"].sum()), len(sub))

    cols = st.columns(len(langs))
    for col, l in zip(cols, langs):
        c, t = stats[l]
        p = round(100 * c / t, 1) if t else 0.0
        col.markdown(
            f'<div class="lang-card"><div class="lang-pct" style="color:{pct_color(p)}">{p:g}%</div>'
            f'<div class="lang-name">{LANG_NAMES.get(l, l)}</div>'
            f'<div class="lang-sub">({c} / {t} correct)</div></div>',
            unsafe_allow_html=True,
        )

    if "en" in stats and stats["en"][1]:
        en_p = 100 * stats["en"][0] / stats["en"][1]
        parts = []
        for l in langs:
            if l != "en" and stats[l][1]:
                parts.append(f"{LANG_NAMES.get(l, l)}: {100 * stats[l][0] / stats[l][1] - en_p:+.1f} pts")
        if parts:
            st.caption("Gap vs English: " + " · ".join(parts))

    st.subheader("Accuracy by language")
    for l in langs:
        c, t = stats[l]
        p = 100 * c / t if t else 0
        st.markdown(
            f'<div class="bar-row"><div class="bar-label">{LANG_NAMES.get(l, l)}</div>'
            f'<div class="bar-wrap"><div class="bar" style="width:{p}%; background:{pct_color(p)}"></div></div>'
            f'<div class="bar-val">{p:.0f}%</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Failure map (accuracy % by question type)")
    fmap = (
        scored.pivot_table(index="qtype", columns="lang", values="is_correct", aggfunc="mean") * 100
    ).round(1)
    fmap = fmap[[l for l in langs if l in fmap.columns]].rename(columns=LANG_NAMES)
    st.dataframe(fmap, use_container_width=True)

    st.subheader("🚨 Hall of Fails")
    try:
        fails = hall_of_fails(data, n=10)
    except Exception:
        fails = pd.DataFrame()
    if len(fails) == 0:
        st.write("No question was answered correctly in English but wrongly in another language.")
    else:
        table = pd.DataFrame(
            {
                "Question": fails["question"],
                "Correct answer": fails["reference"],
                "Model's wrong answer": fails["model_answer"],
                "Language": fails["lang"].map(lambda x: LANG_NAMES.get(x, x)),
            }
        )
        st.dataframe(table, use_container_width=True, hide_index=True)

    st.caption("Raw answers and grades are saved in the results/ folder, so anyone can reproduce them.")


# ---------------- layout ----------------
if "page" not in st.session_state:
    st.session_state["page"] = "Home"

with st.sidebar:
    st.markdown(
        '<div class="brand">🛡️ VeriFlow</div><div class="tagline">Verify. Trust. Repeat.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.radio(
        "Navigation", PAGES, key="page",
        format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
        label_visibility="collapsed",
    )
    st.write("")
    st.caption(f"Model: {GEMINI_MODEL}")

page = st.session_state["page"]
if page == "Home":
    page_home()
elif page == "Ask & Verify":
    page_ask()
elif page == "Paste & Verify":
    page_paste()
else:
    page_benchmark()