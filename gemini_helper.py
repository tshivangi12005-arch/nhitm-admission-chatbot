"""
gemini_helper.py
Grounded Gemini fallback for the NHITM Admission Assistant.

Called only when local FAQ confidence is low (report 4.2.8). Gemini sees only
the NHITM facts (rules JSON + FAQ CSV); any failure returns the abstain message.
"""
import json
import os
from pathlib import Path

import urllib.error
import urllib.request

import google.generativeai as genai

RULES_PATH = Path(__file__).parent / "data" / "eligibility_rules.json"

ABSTAIN = (
    "I don't have enough reliable information for that. "
    "Please contact the NHITM Admission Office at 7710095995 "
    "or visit https://nhitm.ac.in/"
)

# Tried in order. Change the first one with the GEMINI_MODEL environment variable.
MODEL_CANDIDATES = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]  # second is the backup

SYSTEM_INSTRUCTION = f"""
You are the admission assistant for NHITM Thane. Use ONLY the CONTEXT given.
You MAY: summarize college facts; explain that both MHT-CET and JEE Main are accepted;
suggest Computer / IT / AI-DS if the user likes coding; list documents; explain CAP vs
management quota; say a JEE/MHT-CET percentile is not the same as 12th percentage.
You must NOT: invent cut-offs, ranks or parking details; invent fees beyond the context;
answer unrelated questions such as politics or weather.
If the question is unrelated to NHITM admission, or the context does not contain the
answer, reply exactly:
{ABSTAIN}
Keep answers short, clear and helpful.
""".strip()


def load_rules() -> dict:
    if RULES_PATH.exists():
        with open(RULES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_context(faq_df) -> str:
    rules = load_rules()

    faq_lines = [f"Q: {r['question']}\nA: {r['answer']}" for _, r in faq_df.iterrows()]

    placement = rules.get("placement", {})
    if not isinstance(placement, dict):
        placement = {}
    branches = rules.get("branches", [])
    branch_text = ", ".join(branches) if isinstance(branches, list) else str(branches)
    recruiters = placement.get("top_recruiters", [])
    recruiters_text = ", ".join(recruiters) if isinstance(recruiters, list) else str(recruiters)

    return f"""
College: {rules.get('college_name', 'New Horizon Institute of Technology and Management, Thane')}
Location: {rules.get('location', '')}
Website: {rules.get('website', 'https://nhitm.ac.in/')}
Contact: {rules.get('contact', '7710095995')}
Hostel available: {rules.get('hostel', False)}
Scholarship: {rules.get('scholarship', '')}
Branches: {branch_text}
Placement average package: {placement.get('average_package', '')}
Placement highest package: {placement.get('highest_package', '')}
Top recruiters: {recruiters_text}

First Year eligibility rules:
{json.dumps(rules.get('first_year_eligibility', {}), indent=2)}

Direct Second Year (DSE) eligibility rules:
{json.dumps(rules.get('dse_eligibility', {}), indent=2)}

FAQ knowledge base:
{chr(10).join(faq_lines)}
""".strip()


def _call_studio(api_key: str, model_name: str, prompt: str) -> str:
    """Normal Google AI Studio key (starts with 'AIza') via google-generativeai."""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        generation_config={"temperature": 0.2, "max_output_tokens": 2048},
    )
    return (model.generate_content(prompt).text or "").strip()


VERTEX_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"
STUDIO_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"


def _call_rest(api_key: str, model_name: str, prompt: str, url_template: str) -> str:
    """REST call using only the standard library (for keys starting with 'AQ.')."""
    url = url_template.format(m=model_name)
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=40) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"HTTP {e.code}: {detail}")
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def ask_gemini_grounded(question: str, faq_df) -> str:
    """Grounded answer, or the abstain message if the key is missing or every call fails."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        return ABSTAIN

    prompt = f"CONTEXT:\n{build_context(faq_df)}\n\nUSER QUESTION:\n{question}"

    if api_key.startswith("AQ."):
        calls = [lambda n: _call_rest(api_key, n, prompt, STUDIO_URL),
                 lambda n: _call_rest(api_key, n, prompt, VERTEX_URL)]
    else:
        calls = [lambda n: _call_studio(api_key, n, prompt)]

    for name in MODEL_CANDIDATES:
        for call in calls:
            try:
                return call(name) or ABSTAIN
            except Exception as e:
                print(f"Gemini error ({name}):", str(e).replace(api_key, "***")[:200])
    return ABSTAIN
