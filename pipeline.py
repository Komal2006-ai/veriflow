
"""
VeriFlow core pipeline:
answer text -> claims -> evidence search -> verdict + correction
"""

import json
import os
import re
import time

from urllib.parse import urlparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tavily import TavilyClient
from cache import cached

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
VALID_VERDICTS = {"supported", "contradicted", "insufficient"}

_gemini = None
_tavily = None

MIN_GAP = float(os.getenv("GEMINI_MIN_GAP", "4.5"))
_last_call = 0.0


def _get_gemini():
    global _gemini

    if _gemini is None:
        _gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    return _gemini


def _get_tavily():
    global _tavily

    if _tavily is None:
        _tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    return _tavily


def _throttle():
    global _last_call

    wait = MIN_GAP - (time.time() - _last_call)

    if wait > 0:
        time.sleep(wait)

    _last_call = time.time()


def _generate(contents, config=None, retries=5):
    """Gemini call with throttling and retries for rate limits and overload."""

    for attempt in range(retries):
        _throttle()

        try:
            return _get_gemini().models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config
            )

        except Exception as e:
            msg = str(e)

            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in ([\d.]+)s", msg)
                delay = float(m.group(1)) + 2 if m else 20

                print(f"[rate limit] waiting {delay:.0f}s ...")
                time.sleep(delay)
                continue

            if (
                "503" in msg
                or "UNAVAILABLE" in msg
                or "overloaded" in msg.lower()
            ):
                delay = 5 * (2 ** attempt)

                print(
                    f"[server busy] retrying in {delay}s "
                    f"(attempt {attempt + 1}/{retries}) ..."
                )

                time.sleep(delay)
                continue

            raise

    raise RuntimeError("Gemini is busy or rate limited: retries exhausted")


# 1. Gemini JSON response with caching

@cached("gemini_json")
def _gemini_json(prompt):
    """Call Gemini and return parsed JSON. Returns {} on failure."""

    try:
        response = _generate(
            prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
        )

        return json.loads(response.text)

    except Exception as e:
        print(f"[gemini_json error] {e}")
        return {}


@cached("ask")
def ask_model(question):
    """Ask a model a question (used by Ask & Verify and the benchmark)."""

    try:
        response = _generate(question)
        return response.text.strip()

    except Exception as e:
        print(f"[ask_model error] {e}")
        return ""


# 2. Evidence and quote validation helpers

REFERENCE_HINTS = (
    ".gov",
    ".nic.in",
    ".edu",
    ".ac.in",
    "wikipedia.org",
    "britannica.com",
    "who.int",
    "un.org",
    "indiankanoon.org",
    "livelaw.in",
    "barandbench.com",
    "thehindu.com",
    "indianexpress.com",
)


def _is_reference(url):
    """Check whether a URL belongs to a recognized reference domain."""

    host = urlparse(url).netloc.lower()

    return any(hint in host for hint in REFERENCE_HINTS)


_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}


def _norm(s, words=False):
    """Lowercase, convert Devanagari digits, drop commas inside numbers and ordinal
    suffixes, strip punctuation."""
    s = str(s).lower().translate(_DIGITS)          # १९८७ -> 1987
    s = re.sub(r"(?<=\d),(?=\d)", "", s)           # 1,50,000 -> 150000
    s = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", s)   # 26th -> 26
    s = re.sub(r"[^\w]+", " ", s).strip()
    if words:
        s = " ".join(_WORDS.get(t, t) for t in s.split())
    return s


def _quote_is_grounded(claim, quote, evidence):
    """The quote must come from the evidence (85% of its words appear there)
    and contain every number used in the claim."""
    q_tokens = _norm(quote, words=True).split()
    if not q_tokens:
        return False

    corpus = set(
        _norm(" ".join(e.get("content", "") for e in evidence), words=True).split()
    )
    covered = sum(1 for t in q_tokens if t in corpus) / len(q_tokens)
    if covered < 0.85:
        return False

    q_set = set(q_tokens)
    numbers = [t for t in _norm(claim).split() if any(c.isdigit() for c in t)]
    return all(t in q_set for t in numbers)


# 3. Extract factual claims

def extract_claims(text):
    """Split an AI answer into small, checkable factual claims."""

    prompt = f"""Split the text below into separate, atomic FACTUAL claims that can be checked
against evidence (dates, names, numbers, places, laws, events, cited sources).

Rules:
- Each claim must be a complete, self-contained sentence (no pronouns like "it" or "he").
- Skip opinions, advice, greetings, and predictions.
- Keep each claim in the same language as the text.
- For each claim also give "search_query": a short English web search query to verify it.
- Maximum 5 claims.

Return JSON exactly like:
{{"claims": [{{"claim": "...", "search_query": "..."}}]}}

TEXT:
{text}"""

    data = _gemini_json(prompt)

    claims = data.get("claims", [])
    cleaned = []

    for c in claims:
        if isinstance(c, dict) and c.get("claim"):
            cleaned.append(
                {
                    "claim": c["claim"].strip(),
                    "search_query": (
                        c.get("search_query") or c["claim"]
                    ).strip(),
                }
            )

    return cleaned


# 4. Search web evidence with caching

@cached("search")
def search_evidence(query, max_results=5):
    """Search the web for evidence. Returns a list of dictionaries."""

    try:
        response = _get_tavily().search(
            query=query,
            max_results=max_results,
            search_depth="basic",
        )

    except Exception as e:
        print(f"[search error] {e}")
        return []

    evidence = []

    for r in response.get("results", []):
        evidence.append(
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", ""),
                "published_date": r.get("published_date", ""),
            }
        )

    return evidence


# 5. Judge a claim using retrieved evidence

def judge_claim(claim, evidence):
    """Compare a claim ONLY against the retrieved evidence."""
    if not evidence:
        return {
            "verdict": "insufficient",
            "reason": "No evidence was found for this claim.",
            "evidence_quote": "",
            "source_url": "",
            "source_title": "",
            "strength": "weak",
            "correction": None,
        }

    n = len(evidence)
    numbered = "\n\n".join(
        f"[{i}] {e.get('title', '')} ({e.get('url', '')})\n{e.get('content', '')}"
        for i, e in enumerate(evidence)
    )

    prompt = f"""You are a strict fact-checker. Decide whether the CLAIM is supported or
contradicted by the EVIDENCE below. Use ONLY the evidence. Do not use your own knowledge.

Verdicts:
- "supported": the evidence clearly states the claim is true.
- "contradicted": the evidence clearly states something different.
- "insufficient": the evidence does not clearly confirm or contradict it.

Rules:
- If the sources only mention the topic but do not state the specific fact, answer "insufficient".
- "supporting_indices": the numbers of EVERY evidence item that clearly states the claim is true.
- "contradicting_indices": the numbers of EVERY evidence item that clearly states something different.
  If the evidence items disagree with each other, fill in BOTH lists.
- "evidence_quote": one short sentence copied exactly from the evidence that you relied on (empty if none).
- Every number, section number, year, amount and name in the CLAIM must appear in your
  evidence_quote. If the quote does not contain them, answer "insufficient".
- "source_index": the number of the evidence item you relied on (or null).
- "correction": ONLY if verdict is "contradicted" AND the evidence clearly states the right
  fact, write the corrected fact in one sentence. Otherwise null.
- "reason": one short sentence in English explaining the verdict.

Return JSON exactly like:
{{"verdict": "...", "reason": "...", "evidence_quote": "...", "source_index": 0,
  "supporting_indices": [0], "contradicting_indices": [], "correction": null}}

CLAIM:
{claim}

EVIDENCE:
{numbered}"""

    data = _gemini_json(prompt)

    def _indices(key):
        vals = data.get(key) or []
        if not isinstance(vals, list):
            return []
        return [
            i for i in vals
            if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n
        ]

    sup = _indices("supporting_indices")
    con = _indices("contradicting_indices")

    idx = data.get("source_index")
    idx_ok = isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < n

    verdict = str(data.get("verdict", "insufficient")).lower().strip()
    if verdict not in VALID_VERDICTS:
        verdict = "insufficient"
    reason = data.get("reason", "")

    if not sup and idx_ok and verdict == "supported":
        sup = [idx]

    conflict_msg = (
        "Sources disagree about this fact, so it cannot be confirmed. "
        "Check the sources by hand."
    )

    if verdict == "supported":
        if con:
            verdict, reason = "insufficient", conflict_msg
        elif not _quote_is_grounded(claim, data.get("evidence_quote", ""), evidence):
            verdict = "insufficient"
            reason = "The retrieved evidence did not clearly contain this specific fact."
        elif not (any(_is_reference(evidence[i].get("url", "")) for i in sup) or len(sup) >= 2):
            verdict = "insufficient"
            reason = "Only one non-official source supports this claim, so it is not confirmed."
    elif verdict == "contradicted" and sup:
        verdict, reason = "insufficient", conflict_msg

    basis = sup if sup else ([idx] if idx_ok else [])
    strength = (
        "strong"
        if any(_is_reference(evidence[i].get("url", "")) for i in basis)
        else "weak"
    )

    source_url, source_title = "", ""
    if idx_ok:
        source_url = evidence[idx].get("url", "")
        source_title = evidence[idx].get("title", "")

    correction = data.get("correction") if verdict == "contradicted" else None

    return {
        "verdict": verdict,
        "reason": reason,
        "evidence_quote": data.get("evidence_quote", ""),
        "source_url": source_url,
        "source_title": source_title,
        "strength": strength,
        "correction": correction,
    }

# 6. Complete verification pipeline

def verify_text(text):
    """Full pipeline: text -> list of verified claims."""
    from mathcheck import check_math  # imported here to avoid a circular import

    results = []

    for item in extract_claims(text):
        judged = check_math(item["claim"])  # None unless the claim is a calculation

        if judged is None:
            evidence = search_evidence(item["search_query"])
            judged = judge_claim(item["claim"], evidence)

        judged["claim"] = item["claim"]
        results.append(judged)

    return results


# 7. Test pipeline independently

if __name__ == "__main__":

    sample = (
        "India's first satellite, Aryabhata, "
        "was launched in 1975 by NASA."
    )

    print(f"Checking: {sample}\n")

    for r in verify_text(sample):

        icon = {
            "supported": "✅",
            "contradicted": "❌",
            "insufficient": "⚠️",
        }[r["verdict"]]

        print(f"{icon} {r['claim']}")
        print(f"   Reason: {r['reason']}")

        if r["evidence_quote"]:
            print(f"   Evidence: {r['evidence_quote']}")

        if r["source_url"]:
            print(
                f"   Source: {r['source_url']} "
                f"({r['strength']})"
            )

        if r["correction"]:
            print(f"   Correction: {r['correction']}")

        print()
