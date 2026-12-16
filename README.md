# NHITM Admission Assistant

Domain-specific college admission chatbot (NLP mini project): rule-based eligibility,
TF-IDF FAQ retrieval, and a grounded Gemini fallback with safe abstention.

## Run

    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt
    set GEMINI_API_KEY=your_key    # PowerShell: $env:GEMINI_API_KEY="your_key"
                                   # macOS/Linux: export GEMINI_API_KEY=your_key
    streamlit run app.py

The app works without a key; low-confidence questions then get the abstain message.
