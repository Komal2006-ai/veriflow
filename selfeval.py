"""
VeriFlow self-evaluation: runs the evidence + verdict steps on labelled claims
and reports accuracy, false-alarm rate and miss rate.

Usage:
  python selfeval.py        # all claims
  python selfeval.py 5      # first 5 claims (test)
"""
import os
import sys

import pandas as pd

from pipeline import judge_claim, search_evidence


def run(limit=None, csv_name="claims.csv"):
    df = pd.read_csv(os.path.join("data", csv_name), encoding="utf-8-sig").fillna("")
    if limit:
        df = df.head(limit)

    rows = []
    for i, r in df.iterrows():
        print(f"[{i + 1}/{len(df)}] {r['claim']}")
        evidence = search_evidence(r["claim"])
        res = judge_claim(r["claim"], evidence)
        verdict = res["verdict"]
        if verdict == "insufficient" and evidence and not res["reason"]:
            verdict = "error"  # Gemini call failed: excluded from scoring
        rows.append(
            {
                "id": r["id"],
                "label": r["label"],
                "claim": r["claim"],
                "verdict": verdict,
                "reason": res["reason"],
                "correction": res["correction"] or "",
                "source_url": res["source_url"],
            }
        )
    return pd.DataFrame(rows)


def report(res):
    valid = res[res["verdict"] != "error"]
    errors = len(res) - len(valid)
    true_c = valid[valid["label"] == "supported"]
    false_c = valid[valid["label"] == "contradicted"]

    correct = (
        ((valid["label"] == "supported") & (valid["verdict"] == "supported"))
        | ((valid["label"] == "contradicted") & (valid["verdict"] == "contradicted"))
    ).sum()
    decided = valid[valid["verdict"].isin(["supported", "contradicted"])]
    correct_decided = (decided["label"] == decided["verdict"]).sum()

    false_alarms = (true_c["verdict"] == "contradicted").sum()
    missed = (false_c["verdict"] == "supported").sum()
    abstain = (valid["verdict"] == "insufficient").sum()

    def pct(a, b):
        return f"{100 * a / b:.1f}%" if b else "n/a"

    print("\n=== VeriFlow self-evaluation ===")
    print(f"Claims scored: {len(valid)} (errors excluded: {errors})")
    print(f"Overall accuracy (abstaining counts as wrong): {correct}/{len(valid)} = {pct(correct, len(valid))}")
    print(f"Accuracy when it gives a verdict: {correct_decided}/{len(decided)} = {pct(correct_decided, len(decided))}")
    print(f"False-alarm rate (true claim flagged wrong): {false_alarms}/{len(true_c)} = {pct(false_alarms, len(true_c))}")
    print(f"Miss rate (false claim called supported): {missed}/{len(false_c)} = {pct(missed, len(false_c))}")
    print(f"Not-enough-evidence rate: {abstain}/{len(valid)} = {pct(abstain, len(valid))}")

    caught = false_c[false_c["verdict"] == "contradicted"]
    with_fix = (caught["correction"] != "").sum()
    print(f"Wrong claims caught: {len(caught)}, of which a correction was given: {with_fix}")

    wrong = valid[
        ((valid["label"] == "supported") & (valid["verdict"] != "supported"))
        | ((valid["label"] == "contradicted") & (valid["verdict"] != "contradicted"))
    ]
    if len(wrong):
        print("\nClaims it got wrong or could not decide (check these by hand):")
        for _, r in wrong.iterrows():
            print(f"  #{r['id']} [{r['label']} -> {r['verdict']}] {r['claim']}")


if __name__ == "__main__":
    # usage: python selfeval.py [limit or 0] [csv file in data/]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "0" else None
    csv_name = sys.argv[2] if len(sys.argv) > 2 else "claims.csv"
    tag = "" if csv_name == "claims.csv" else "_" + os.path.splitext(csv_name)[0]

    results = run(limit, csv_name)
    os.makedirs("results", exist_ok=True)
    results.to_csv(
        os.path.join("results", f"selfeval{tag}.csv"), index=False, encoding="utf-8-sig"
    )
    report(results)