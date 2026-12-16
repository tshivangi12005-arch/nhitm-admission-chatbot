import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from gemini_helper import ask_gemini_grounded

BASE_DIR = Path(__file__).parent
FAQ_PATH = BASE_DIR / "data" / "faq.csv"
RULES_PATH = BASE_DIR / "data" / "eligibility_rules.json"


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_faq():
    df = pd.read_csv(FAQ_PATH, quotechar='"', skipinitialspace=True)
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    return df


@st.cache_data
def load_rules():
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def build_vectorizer(questions):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(questions)
    return vectorizer, matrix


# ----------------------------------------------------------------------------
# Slot filling (report 4.2.4, Table 1)
# ----------------------------------------------------------------------------
BRANCHES = {
    "computer engineering": ["computer engineering", "comp engg", "computer engg"],
    "information technology": ["information technology", "it branch"],
    "computer science and design": ["computer science and design", "csd"],
    "artificial intelligence and data science": ["ai ds", "ai-ds", "data science", "aids", "artificial intelligence"],
    "civil engineering": ["civil"],
    "mechanical engineering": ["mechanical", "mech"],
    "mechatronics engineering": ["mechatronics"],
}


def has_word(text: str, words) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def extract_slots(text: str) -> dict:
    t = text.lower()
    slots = {"admission_type": None, "category": None, "percent": None, "exam": None, "branch": None}

    if has_word(t, ["dse", "diploma", "lateral", "direct second"]):
        slots["admission_type"] = "dse"
    elif has_word(t, ["first year", "12th", "hsc", "fe admission"]):
        slots["admission_type"] = "fe"

    patterns = {
        "obc": r"\bobc\b", "ews": r"\bews\b", "sbc": r"\bsbc\b", "sc": r"\bsc\b",
        "st": r"\bst\b", "nt": r"\bnt\b|\bvj\b|\bvjnt\b", "open": r"\bopen\b|\bgeneral\b",
    }
    for category, pattern in patterns.items():
        if re.search(pattern, t):
            slots["category"] = category
            break

    # A number attached to "percentile" is not a 12th / diploma percentage
    marks = re.sub(r"\d+(?:\.\d+)?\s*%?\s*(?:ile\b|percentile)|percentile\s*(?:is|of|:)?\s*\d+(?:\.\d+)?", " ", t)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|percentage|marks)", marks)
    if m and float(m.group(1)) <= 100:
        slots["percent"] = float(m.group(1))

    if has_word(t, ["jee"]):
        slots["exam"] = "JEE Main"
    elif has_word(t, ["cet", "mhtcet"]):
        slots["exam"] = "MHT-CET"

    for name, keys in BRANCHES.items():
        if has_word(t, keys):
            slots["branch"] = name
            break
    return slots


# ----------------------------------------------------------------------------
# Rule-based eligibility engine (report 4.2.5)
# ----------------------------------------------------------------------------
def is_eligibility_query(text: str, slots: dict) -> bool:
    t = text.lower()
    keywords = ["eligible", "eligibility", "can i get admission", "want admission", "am i eligible",
                "first year admission", "dse admission", "direct second", "diploma admission"]
    if slots["percent"] is not None:
        return True
    if slots["admission_type"] is not None and has_word(t, keywords + ["first year", "dse", "diploma"]):
        # "documents / fees for DSE" are FAQ questions, not eligibility checks
        if not has_word(t, ["document", "documents", "fee", "fees", "scholarship", "hostel"]):
            return True
    return has_word(t, keywords) and not has_word(t, ["scholarship"])


def reason_eligibility(slots: dict, rules: dict):
    if slots["percent"] is None and slots["admission_type"] is None and slots["category"] is None:
        return None

    admission_type = slots["admission_type"] or "fe"
    category = slots["category"] or "open"
    percent = slots["percent"]

    if admission_type == "dse":
        spec = rules["dse_eligibility"]
        type_line = "Direct Second Year (DSE / Diploma / Lateral Entry)"
        process = (
            "For DSE admission at NHITM:\n"
            "1. You must have a Diploma in Engineering in a relevant branch.\n"
            "2. CET is **not** required.\n"
            "3. Admission is through **CAP**, based on Diploma marks.\n"
            "4. MahaDBT scholarship can be available if you take admission through CAP."
        )
        ask = "Share your **Diploma percentage** and **category** (example: 71% OBC) to check eligibility."
    else:
        spec = rules["first_year_eligibility"]
        type_line = "First Year (after 12th / HSC)"
        process = (
            "For First Year admission at NHITM:\n"
            "1. You need 12th with Physics, Chemistry and Mathematics.\n"
            "2. Appear for **MHT-CET** or **JEE Main**.\n"
            "3. Take part in **CAP** counselling.\n"
            "4. Management quota seats may also be available."
        )
        ask = "Share your **12th PCM percentage** and **category** (example: 72% OBC) to check eligibility."

    needed = spec["minimum_percentage"]["open" if category == "open" else "reserved"]
    cat_label = category.upper()
    branch_line = f"\n\nBranch mentioned: **{slots['branch'].title()}**." if slots["branch"] else ""

    if percent is None:
        return (f"**{type_line}**\n\n{process}\n\nMinimum marks for **{cat_label}**: **{needed}%**."
                f"{branch_line}\n\n{ask}\n\nFinal seat allotment depends on CAP rank and yearly cutoffs.")

    if percent >= needed:
        result = "You **meet the minimum academic eligibility** based on the marks you shared."
    else:
        result = (f"Based on the marks you shared, you are **below the minimum {needed}%** "
                  f"for {cat_label} category.")

    return (f"**{type_line}**\n\nCategory: **{cat_label}**  \nYour marks: **{percent}%**  \n"
            f"Minimum required: **{needed}%**\n\n{result}\n\n{process}{branch_line}\n\n"
            "This is only a minimum-eligibility check, not a seat guarantee.")


# ----------------------------------------------------------------------------
# FAQ retrieval and routing (report 4.2.6 - 4.3, Figure 2)
# ----------------------------------------------------------------------------
def search_faq(query: str, df, vectorizer, matrix, threshold=0.28):
    scores = cosine_similarity(vectorizer.transform([query]), matrix).flatten()
    idx = int(scores.argmax())
    score = float(scores[idx])
    if score < threshold:
        return None, score
    row = df.iloc[idx]
    return {"question": row["question"], "answer": row["answer"]}, score


def answer_query(user_text: str, df, rules, vectorizer, matrix) -> str:
    text = user_text.strip()
    if not text:
        return "Please type a question about NHITM admission."

    lower = text.lower().rstrip(" .!?")
    if lower in ["hi", "hello", "hey", "good morning", "good evening"]:
        return ("Hello. I can help with NHITM Thane admissions — First Year, DSE, "
                "eligibility, fees, hostel, placements, and documents.")
    if lower in ["thanks", "thank you", "thankyou", "ok thank you", "ok thanks", "ok", "okay"] \
            or re.fullmatch(r"thank(s| you)( so much| very much)?", lower):
        return "You're welcome. If you have another admission question, feel free to ask."

    slots = extract_slots(text)

    # Special case: CET / JEE applicability (First Year only)
    if (slots["exam"] and slots["admission_type"] != "dse" and slots["percent"] is None
            and has_word(lower, ["applicable", "accepted", "accept", "need", "needed", "required", "instead"])):
        return ("Yes. For **First Year** admission at NHITM, both **MHT-CET** and **JEE Main** are "
                "accepted through CAP. You can apply with either score; you do not need both.\n\n"
                "Note: a CET/JEE **percentile** is not the same as 12th **percentage**. "
                "Eligibility still needs 12th PCM marks (45% Open / 40% Reserved).")

    if is_eligibility_query(text, slots):
        reasoned = reason_eligibility(slots, rules)
        if reasoned:
            return reasoned

    # Open-ended requests need summarising or advice, not a nearest FAQ row (report Table 4)
    open_ended = re.search(r"\bsummary\b|\bsummari[sz]e\b|\blike coding\b|\btake note\b", lower)
    hit, score = search_faq(text, df, vectorizer, matrix)
    if hit and score >= 0.38 and not open_ended:
        return hit["answer"]

    return ask_gemini_grounded(text, df) + "\n\n_Source: grounded assistant_"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="NHITM Admission Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600&family=Source+Sans+3:wght@400;500;600&display=swap');
.stApp { background: #f6f1ea; color: #2b2420; font-family: "Source Sans 3", sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 980px; }
[data-testid="stSidebar"] { background: #efe7dc; border-right: 1px solid #e4d8c8; }
.hero {
    background: #fffdf9; border: 1px solid #eadfd2; border-radius: 28px;
    padding: 28px 32px 22px 32px; box-shadow: 0 10px 30px rgba(80, 50, 20, 0.06); margin-bottom: 8px;
}
.kicker { letter-spacing: 0.22em; text-transform: uppercase; font-size: 0.72rem; color: #a1784c; margin-bottom: 8px; }
.hero h1 { font-family: "Playfair Display", serif; font-size: 2.3rem; font-weight: 600; color: #241c16; margin: 0; }
.hero p { margin: 8px 0 0 0; color: #6d6258; font-size: 1.02rem; }
.stButton > button {
    background: #fffdf9; color: #3b3129; border: 1px solid #dfd0bf;
    border-radius: 999px; padding: 0.55rem 0.9rem; font-weight: 500;
}
.stButton > button:hover { background: #b08d57; color: white; border-color: #b08d57; }
[data-testid="stChatMessage"] {
    background: #fffdf9; border: 1px solid #eadfd2; border-radius: 20px; padding: 4px 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

try:
    faq_df = load_faq()
    rules = load_rules()
    vectorizer, matrix = build_vectorizer(faq_df["question"].tolist())
except Exception as e:
    st.error(f"Could not load data files. Details: {e}")
    st.stop()

with st.sidebar:
    st.markdown("### NHITM Thane")
    st.caption("Admission desk")
    st.write(rules.get("location", ""))
    st.divider()
    st.write(rules.get("website", "https://nhitm.ac.in/"))
    st.write(rules.get("contact", "7710095995"))
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    """
<div class="hero">
  <div class="kicker">New Horizon Institute · Thane</div>
  <h1>Admission Assistant</h1>
  <p>Calm, clear guidance for First Year and Direct Second Year admissions.</p>
</div>
""",
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
quick = [
    ("DSE admission", "I want admission in DSE"),
    ("First Year", "I want first year admission"),
    ("Hostel", "Is hostel available?"),
    ("Placements", "What is the highest package?"),
]
for col, (label, q) in zip([c1, c2, c3, c4], quick):
    if col.button(label, use_container_width=True):
        st.session_state.pending_question = q

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome. Ask about eligibility, DSE, fees, documents, or placements. You can also tap a suggestion above.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Write your question here...")
if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    reply = answer_query(prompt, faq_df, rules, vectorizer, matrix)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
