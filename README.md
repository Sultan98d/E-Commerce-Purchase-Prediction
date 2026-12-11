# E-Commerce Purchase Prediction
## 1. What it does
Marketing analysts can explore historical shopping sessions and estimate purchase propensity for a session. The app displays both outcome probabilities and held-out evaluation, including mistakes.
## 2. Where it runs
Local only: Streamlit at http://localhost:8501 and FastAPI at http://127.0.0.1:8000. API_URL can override the server address. No public deployment is claimed.
## 3. What is in the repository
- data/: original UCI CSV, Online Shoppers Purchasing Intention Dataset, CC BY 4.0; https://doi.org/10.24432/C5F88Q (Sakar and Kastro, 2018).
- server/: reproducible training, API and pinned dependencies; model and evaluation JSON are generated locally.
- client/: Streamlit interface and pinned dependencies.
- tests/: HTTP integration tests.
- screenshots/: actual local browser evidence.
- presentation/: 10-slide presentation and recording guide.
## 4. How to run it locally
Use Python 3.12 or 3.13. Open two terminals at the repository root. Server terminal:
```sh
cd server
python -m pip install -r requirements.txt
python train_model.py
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Client terminal (from repository root):
```sh
cd client
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501. Check http://127.0.0.1:8000/health. With both running, use a third terminal at repository root: `python tests/test_api.py`. Stop server, refresh client and verify friendly error; restart server and refresh. Training may take several minutes depending on hardware. Use a clean Python environment if possible. No model download is needed.
## 5. Limits
Historical UCI session summaries are not live partial-session observations. Prediction assumes a fixed observation window before outcome; the dataset cannot verify that timing. Exclude PageValues, BounceRates and ExitRates conservatively. Collapse identical retained feature/label profiles and exclude profiles with conflicting labels before stratified 80/20 split; this changes the target population. No chronological or external validation. Select by five-fold training average precision; sigmoid calibration uses training folds only. Threshold 0.50 is a conventional demonstration threshold, not optimized for business costs; 0.40–0.60 is a heuristic close-decision band (class probability gap below 0.20). Test recall is low. Do not use for automated targeting, pricing or individual consequential decisions. Numeric range and category validation do not establish that a combination is realistic. Anonymized codes limit interpretation.
## 6. AI use
ChatGPT assisted with methodology, implementation, evaluation, documentation and presentation draft, and executed server tests in its environment. Sultan selected the project topic and supplied the dataset. Sultan ran training and both services on Windows (Python 3.13.7), verified three historical predictions, reviewed all four pages, and tested server shutdown and recovery. ChatGPT updated the packaging and presentation. Recording and GitHub publication remain pending.
