"""
VeriFlow benchmark: asks each question in English, Hindi and Marathi,
grades the answers against the answer key, and saves the results.

Usage:
  python benchmark.py        # all questions
  python benchmark.py 5      # first 5 questions only (use this while testing)
"""
import os
import re
import sys
import time

import pandas as pd

from pipeline import GEMINI_MODEL, _gemini_json, ask_model

LANGS = {"en": "q_en", "hi": "q_hi", "mr": "q_mr", "hing": "q_hinglish"}
PAUSE_SECONDS = 1.0  # small pause between questions to avoid rate limits
SUFFIX = "\n\n(Answer in the same language as the question, in one or two short sentences.)"


def grade_answers(question_en, reference, answers):
    """One judge call per question: grades all language answers together."""
    block = "\n".join(f"{lang}: {ans or '(no answer)'}" for lang, ans in answers.items())
    example = "{" + ", ".join(f'"{lang}": "..."' for lang in answers) + "}"
    prompt = f"""You are grading answers to a factual question against a reference answer.

Question (English): {question_en}
Reference answer: {reference}

For each answer below (written in different languages; "hing" means Hindi written in
English letters), reply with one of:
- "correct": it states the same fact as the reference (ignore language, wording, and
  numeral script, e.g. १९७५ means 1975)
- "incorrect": it states a different fact or contradicts the reference
- "no_answer": it refuses or does not answer

Return JSON exactly like: {example}

ANSWERS:
{block}"""
    data = _gemini_json(prompt)
    grades = {}
    for lang in answers:
        g = str(data.get(lang, "error")).lower().strip()
        grades[lang] = g if g in {"correct", "incorrect", "no_answer"} else "error"
    return grades


def run_benchmark(limit=None, csv_name="questions.csv"):
    df = pd.read_csv(os.path.join("data", csv_name), encoding="utf-8-sig").fillna("")

    rows = []
    for i, q in df.iterrows():
        print(f"[{i + 1}/{len(df)}] {q['q_en']}")
        answers = {}
        questions = {}
        for lang, col in LANGS.items():
            question = str(q.get(col, "")).strip()
            if question:  # skip languages that have no question in the CSV
                questions[lang] = question
                answers[lang] = ask_model(question + SUFFIX)

        grades = grade_answers(q["q_en"], q["answer_key"], answers)
        for lang in answers:
            if not answers[lang]:
                grades[lang] = "error"  # failed call: excluded from scoring, not counted as wrong

        for lang in answers:
            rows.append(
                {
                    "id": q["id"],
                    "topic": q["topic"],
                    "qtype": q["qtype"],
                    "lang": lang,
                    "question": questions[lang],
                    "reference": q["answer_key"],
                    "model_answer": answers[lang],
                    "grade": grades[lang],
                }
            )
        time.sleep(PAUSE_SECONDS)

    return pd.DataFrame(rows)


def summarise(results):
    scored = results[results["grade"].isin(["correct", "incorrect", "no_answer"])].copy()
    scored["is_correct"] = scored["grade"] == "correct"

    by_lang = (
        scored.groupby("lang")["is_correct"].agg(["mean", "sum", "count"]).reset_index()
    )
    by_lang["accuracy_%"] = (by_lang["mean"] * 100).round(1)
    by_lang = by_lang.rename(columns={"sum": "correct", "count": "total"})[
        ["lang", "correct", "total", "accuracy_%"]
    ]

    failure_map = (
        scored.pivot_table(
            index="qtype", columns="lang", values="is_correct", aggfunc="mean"
        )
        * 100
    ).round(1)

    return by_lang, failure_map


def hall_of_fails(results, n=5):
    """Questions the model got right in English but wrong in another language."""
    wide = results.pivot(index="id", columns="lang", values="grade")
    other = [c for c in wide.columns if c != "en"]
    ids = wide[
        (wide["en"] == "correct") & (wide[other] == "incorrect").any(axis=1)
    ].index
    return results[(results["id"].isin(ids)) & (results["grade"] == "incorrect")].head(n)


if __name__ == "__main__":
    # usage: python benchmark.py [limit or 0] [csv file in data/]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "0" else None
    csv_name = sys.argv[2] if len(sys.argv) > 2 else "questions.csv"
    tag = "" if csv_name == "questions.csv" else "_" + os.path.splitext(csv_name)[0]

    results = run_benchmark(limit, csv_name)

    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", GEMINI_MODEL) + tag
    os.makedirs("results", exist_ok=True)
    results.to_csv(
        os.path.join("results", f"benchmark_{safe_model}.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    by_lang, failure_map = summarise(results)
    by_lang.to_csv(os.path.join("results", f"summary_{safe_model}.csv"), index=False)
    failure_map.to_csv(
        os.path.join("results", f"failure_map_{safe_model}.csv"), encoding="utf-8-sig"
    )

    print(f"\n=== Language Gap Score ({safe_model}) ===")
    print(by_lang.to_string(index=False))
    print("\n=== Failure map (accuracy % by question type) ===")
    print(failure_map.to_string())

    fails = hall_of_fails(results)
    if len(fails):
        print("\n=== Hall of Fails (right in English, wrong in another language) ===")
        for _, r in fails.iterrows():
            print(f"\n[{r['lang']}] {r['question']}")
            print(f"  Model said: {r['model_answer']}")
            print(f"  Reference:  {r['reference']}")