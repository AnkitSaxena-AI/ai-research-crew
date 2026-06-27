# Reproduction steps

## 1. Setup
```bash
git clone https://github.com/AnkitSaxena-AI/ai-research-crew.git
cd ai-research-crew
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Add a key (free)
```bash
cp .env.example .env          # Windows: copy .env.example .env
# paste your free Groq key from https://console.groq.com/keys into GROQ_API_KEY
```
No key handy? Skip this — pick **Demo mode (no LLM key)** in the app sidebar to run the
full agent flow with heuristic synthesis (DuckDuckGo search is keyless).

## 3. Run the app
```bash
streamlit run app/app.py
# Windows (PowerShell blocks venv activate): .venv\Scripts\python.exe -m streamlit run app/app.py
```
Enter a topic (or pick a sample) → **Run the crew** → watch the agents work → download the brief.

## 4. Run the offline tests (no key, no network)
```bash
pip install -r requirements-dev.txt
pytest -q          # 7 passed
```

## 5. Deploy (Streamlit Community Cloud)
1. Push to GitHub (see README).
2. share.streamlit.io → New app → repo → main file `app/app.py`.
3. **Advanced → Secrets**: add `GROQ_API_KEY = "..."` (read server-side only; never in a widget).
4. Deploy → copy the live URL into the README badge.
