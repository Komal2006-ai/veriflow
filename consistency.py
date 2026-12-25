"""Cross-language consistency: did the model grade the same in every language for each question?"""
import os
import re

import pandas as pd

from pipeline import GEMINI_MODEL

safe = re.sub(r"[^A-Za-z0-9._-]", "_", GEMINI_MODEL)
parts = []
for tag in ["", "_hard"]:
    path = os.path.join("results", f"benchmark_{safe}{tag}.csv")
    if os.path.exists(path):
        parts.append(pd.read_csv(path, encoding="utf-8-sig").fillna(""))

data = pd.concat(parts)
data = data[data["grade"].isin(["correct", "incorrect", "no_answer"])]

acc = data.assign(ok=data["grade"] == "correct").groupby("lang")["ok"].agg(["sum", "count"])
acc["accuracy_%"] = (100 * acc["sum"] / acc["count"]).round(1)
print("=== Accuracy per language (all questions) ===")
print(acc.to_string())

wide = data.pivot(index="id", columns="lang", values="grade").dropna()
same = wide.nunique(axis=1) == 1
print(f"\n=== Cross-language consistency ===")
print(f"Questions compared: {len(wide)}")
print(f"Same result in every language: {same.sum()}/{len(wide)} = {100 * same.mean():.1f}%")
print("\nInconsistent questions:")
print(wide[~same].to_string())