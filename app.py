"""
VeriFlow Streamlit app:
  Tab 1: Ask & Verify   (type a question -> AI answers -> we verify the answer)
  Tab 2: Paste & Verify (paste an answer from any AI tool -> we verify it)
  Tab 3: Benchmark results (Language Gap Score, failure map, Hall of Fails)
"""
import glob
import os
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from benchmark import hall_of_fails
from pipeline import GEMINI_MODEL, ask_model, verify_text

st.set_page_config(page_title="VeriFlow", page_icon="✅", layout="wide")

ICONS = {"supported": "✅", "contradicted": "❌", "insufficient": "⚠️"}
LABELS = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "insufficient": "Not enough evidence",
}
LANG_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "hing": "Hinglish"}

# Plain-code rule for source quality (more consistent than asking the model)
REFERENCE_HINTS = (
    ".gov", ".nic.in", ".edu", ".ac.in", "wikipedia.org", "britannica.com",
    "who.int", "un.org", "nasa.gov", "isro.gov.in", "rbi.org.in", "sebi.gov.in",
)


def source_type(url):
    host = urlparse(url).netloc.lower()
    if any(h in host for h in REFERENCE_HINTS):
        return "Official / reference source"
    return "Other source"


def show_results(results):
    if not results:
        st.warning("No checkable factual claims were found in this answer.")
        return

    counts = {k: sum(1 for r in results if r["verdict"] == k) for k in ICONS}
    st.markdown(
        f"**Summary:** ✅ {counts['supported']} supported · "
        f"❌ {counts['contradicted']} contradicted · "
        f"⚠️ {counts['insufficient']} not enough evidence"
    )

    for r in results:
        with st.container(border=True):
            st.markdown(f"{ICONS[r['verdict']]} **{r['claim']}**")
            st.caption(f"{LABELS[r['verdict']]}: {r['reason']}")
            if r["correction"]:
                st.success(f"Correct answer: {r['correction']}")
            if r["evidence_quote"]:
                st.markdown(f"> {r['evidence_quote']}")
            if r["source_url"]:
                st.markdown(
                    f"[{r['source_title'] or r['source_url']}]({r['source_url']}) "
                    f"· {source_type(r['source_url'])}"
                )


def run_verification(answer_text):
    with st.spinner("Checking each claim against independent evidence (about 30-60 seconds)..."):
        results = verify_text(answer_text)
    show_results(results)


st.title("✅ VeriFlow")
st.caption("Measuring and fixing the trust gap in GenAI for Indian-language users")

tab1, tab2, tab3 = st.tabs(["Ask & Verify", "Paste & Verify", "Benchmark results"])

# ---------------- Tab 1 ----------------
with tab1:
    st.write("Type a question in English, Hindi, or Marathi. We get an AI answer, then verify it.")
    question = st.text_input("Your question", key="ask_q")
    if st.button("Ask and verify", type="primary", key="ask_btn"):
        if not question.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Getting the AI's answer..."):
                answer = ask_model(question.strip())
            if not answer:
                st.error("No answer came back. Check your API key and quota, then try again.")
            else:
                st.subheader("AI's answer")
                st.write(answer)
                st.subheader("Verification")
                run_verification(answer)

# ---------------- Tab 2 ----------------
with tab2:
    st.write("Paste an answer from ChatGPT, Gemini, or any AI tool to check it.")
    pasted = st.text_area("AI answer to check", height=200, key="paste_a")
    if st.button("Verify this answer", type="primary", key="paste_btn"):
        if not pasted.strip():
            st.warning("Please paste an answer first.")
        else:
            run_verification(pasted.strip())

# ---------------- Tab 3 ----------------
with tab3:
    files = sorted(glob.glob(os.path.join("results", "benchmark_*.csv")))
    if not files:
        st.info("No benchmark results yet. Run `python benchmark.py` first.")
    else:
        names = [os.path.basename(f)[len("benchmark_"):-len(".csv")] for f in files]
        default = names.index(GEMINI_MODEL) if GEMINI_MODEL in names else 0
        model = st.selectbox("Model", names, index=default)

        data = pd.read_csv(
            os.path.join("results", f"benchmark_{model}.csv"), encoding="utf-8-sig"
        ).fillna("")
        scored = data[data["grade"].isin(["correct", "incorrect", "no_answer"])].copy()
        scored["is_correct"] = scored["grade"] == "correct"

        st.subheader("Language Gap Score")
        by_lang = scored.groupby("lang")["is_correct"].agg(["mean", "sum", "count"])
        by_lang["Accuracy %"] = (by_lang["mean"] * 100).round(1)
        by_lang.index = [LANG_NAMES.get(i, i) for i in by_lang.index]
        by_lang = by_lang.rename(columns={"sum": "Correct", "count": "Total"})
        st.bar_chart(by_lang["Accuracy %"])
        st.dataframe(by_lang[["Correct", "Total", "Accuracy %"]])

        st.subheader("Failure map (accuracy % by question type)")
        fmap = (
            scored.pivot_table(index="qtype", columns="lang", values="is_correct", aggfunc="mean") * 100
        ).round(1)
        fmap = fmap.rename(columns=LANG_NAMES)
        st.dataframe(fmap)

        st.subheader("Hall of Fails")
        fails = hall_of_fails(data, n=8)
        if len(fails) == 0:
            st.write("No question was answered correctly in English but wrongly in Hindi/Marathi.")
        else:
            for _, r in fails.iterrows():
                with st.container(border=True):
                    st.markdown(f"**[{LANG_NAMES.get(r['lang'], r['lang'])}]** {r['question']}")
                    st.markdown(f"❌ Model said: {r['model_answer']}")
                    st.markdown(f"✅ Reference: {r['reference']}")

        st.caption("Raw answers and grades: results/ folder (reproducible).")