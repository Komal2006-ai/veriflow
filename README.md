# veriflow
Measuring and fixing the trust gap in GenAI for Indian-language users
# VeriFlow

**Measuring and fixing the trust gap in GenAI for Indian-language users.**
GHCI 27 Hackathon · Track: Break the Machine (Stress-Testing GenAI)

## What it does
VeriFlow has two parts that share one engine:

1. **Benchmark:** asks the same factual questions in English, Hindi, Marathi and Hinglish, grades the answers against a verified answer key, and reports accuracy per language, a failure map, and cross-language consistency.
2. **Verifier:** takes an AI answer (typed as a question, or pasted from any AI tool), splits it into claims, searches for independent evidence, and returns a verdict per claim with the evidence, the source, and a correction when the claim is wrong.

## Features (built and working)
- Ask & Verify and Paste & Verify (English, Hindi, Marathi, Hinglish)
- Claim-by-claim verdicts: Verified / Incorrect / Uncertain
- Evidence excerpt and source link for every verdict
- Corrected answer for wrong claims
- Source rules: the quote must come from the retrieved text, sources that disagree give "Uncertain", and a single non-official source is not enough to verify
- Math check in plain code (arithmetic, percentages, loan EMI)
- Benchmark dashboard: language scores, failure map, Hall of Fails
- Cross-language consistency check
- Self-evaluation of the verifier on labelled claims
- Reproducible runs: all model answers and searches are cached in `results/cache.json`

**Planned, not built yet:** a citation-existence check, a browser extension, and code verification.

## Results (model tested: gemini-3.5-flash-lite)

| Test | Result |
|---|---|
| Easy set, 50 questions x 4 languages | 100% in every language |
| Hard set, 25 questions x 4 languages | 96% (24/25) in every language |
| All 75 questions | 98.7% in every language; same result across all four languages on 72/75 questions (96%) |
| Verifier, original 40 claims (v1 / v2 / v3) | 97.5% / 89.7% / 97.5% overall; no false verdicts |
| Verifier, fresh 20 unseen claims | 90.0% (18/20); 0 false alarms, 0 misses; 2 abstentions |
| Math check | 6/6 on a small test |

**Findings**
- On this model we found **no language gap** on average, but individual answers can differ by language (for example, the first Marathi Jnanpith winner was named wrongly only in Marathi).
- Failures cluster in legal section numbers and regional facts.
- **Real verifier failure:** a student blog wrongly says BSA Section 61 replaced Evidence Act Section 65B (the correct section is 63). The first version marked this "Verified". We added source-agreement rules, and it now says "Uncertain". Version 2 and 3 scores were produced after seeing this failure, so only the fresh-20 result is an unseen test.

## How it works
```
 User question or pasted answer
            |
            v
   Streamlit app (app.py)
            |
            v
 pipeline.py: extract claims (Gemini)
            |
     +------+---------------------+
     |                            |
 calculation?                factual claim
     |                            |
 mathcheck.py              Tavily web search
 (Python, no AI)                  |
     |                     judge claim (Gemini)
     |                     + source rules in code
     +------------+---------------+
                  |
                  v
   Verdict + evidence + correction
```

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/Komal2006-ai/veriflow.git
cd veriflow
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env     # then add your own GEMINI_API_KEY and TAVILY_API_KEY
streamlit run app.py
```

## Reproduce the results
```powershell
python benchmark.py                      # easy set (data/questions.csv)
python benchmark.py 0 hard.csv           # hard set (data/hard.csv)
python consistency.py                    # cross-language consistency
python selfeval.py                       # verifier on data/claims.csv
python selfeval.py 0 claims_fresh.csv    # verifier on unseen claims
python mathcheck.py                      # math check tests
```
Raw answers and grades are saved in `results/`. Free-tier limits apply, and answers from AI models can vary slightly between runs.

## Project structure
`app.py` interface · `pipeline.py` claim extraction, search, verdict rules · `mathcheck.py` code-based math check · `benchmark.py` multilingual benchmark · `selfeval.py` verifier evaluation · `consistency.py` cross-language consistency · `data/` question and claim sets · `results/` outputs and cache

## Limitations
- Verdicts depend on the web sources found. A wrong source can mislead the verifier, so it is cautious and often answers "Uncertain".
- Two websites that copy each other can look like independent agreement.
- Evaluation sets are small (75 questions, 60 claims), so results show tendencies, not precise rates.
- Only one model was benchmarked, and only on factual recall questions.
- The self-evaluation tests single claims, not full claim extraction from long answers.
- The math check covers arithmetic, percentages and loan EMIs only.

## Responsible AI and privacy
- Nothing the user types is stored by the app. Search and model calls go to Google Gemini and Tavily.
- API keys live in `.env`, which is not in the repository.
- Every verdict shows its source. Opinions are not verified, and the tool says "Uncertain" instead of guessing.
- It supports checking, not replacing, human judgement, especially for legal, medical or financial decisions.

## Future work
Browser extension, code verification, citation-existence check, more languages, more models, larger test sets.

## Team
Komal Manoj Jha (team lead) · Gandharv Jadhav
