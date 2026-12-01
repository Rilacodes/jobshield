# JobShield

An ML toolbox that helps career advisors spot job-posting scams. JobShield scores postings for scam risk, explains why in plain language, and walks a non-expert through the full modeling workflow behind the score.

**Live app: https://isthisjobreal.streamlit.app/** (free hosting; if it's asleep, click the wake-up button and wait about 30 seconds).

BSAN 750 Final Group Project, Fall 2026.

## The 8 steps

| # | Step | Status |
|---|---|---|
| 1 | Upload | Working: upload a CSV or load the EMSCAD sample; preview, missing values, column types, class balance, ID-column check |
| 2 | Define problem | Working: choose the target and which value means scam; class balance; shows why a do-nothing model scores high accuracy but catches no scams |
| 3 | Explore | Working: red flags, scam rate by category, scam phrases in posting text, description length (each with a chart and a table view) |
| 4 | Prepare | Working: stratified train/test split first, then one scikit-learn pipeline (red flags + NLP signals, category dummies, TF-IDF words) fit on training postings only; no-leakage checklist |
| 5 | Model & tune | Working: LASSO logistic regression, random forest, gradient boosting (XGBoost) and a neural network, each tuned by stratified k-fold CV (AUC) on training postings only; comparison chart, tuning curve, features LASSO keeps |
| 6 | Evaluate | Working: one-time test-set check (AUC, PR AUC, log loss, ROC curves, CV-vs-test overfitting check); cutoff chosen by cost from out-of-fold training predictions; recall, precision, F1, confusion matrix and cost on the test set; optional stress-test upload |
| 7 | Interpret | Working: permutation importance for any model (AUC drop when each piece of information is scrambled), LASSO red flags with direction ranked by standardized effect, and bootstrap stability (cluster bootstrap) |
| 8 | Check a posting | Working: paste a posting (or try a sample) for a 0-100 trust score, Low/Medium/High risk tier at the step 6 cutoff, the reasons that moved this posting's score, FTC/BBB warning signs, the most similar known scam, and a plain-language explanation (AI when the OpenAI key is set). Recruiter-message mode checks warning signs without a model score |

## Run it on your computer

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. To use the EMSCAD sample, put `fake_job_postings.csv` in `data/` (see `data/README.md`).

To run the tests:

```bash
pytest
```

## Project layout

```
app.py            starts the app and lists the 8 steps in the sidebar
app_pages/        one file per step (1_upload.py ... 8_check_posting.py)
src/state.py      how steps share data: always read and write through these helpers
src/data.py       loading and summarizing data (no Streamlit, so it is testable)
src/ui.py         shared page pieces
src/charts.py     shared chart style (use it so all charts match)
src/features.py   the feature pipeline; step 8 reuses it to score a pasted posting
src/models.py     model specs, plain-language knob explanations, CV tuning
src/evaluate.py   test metrics, cost curves, cutoff choice
src/interpret.py  permutation importance, LASSO effects, bootstrap
src/check.py      scoring one posting, its reasons, warning-sign rules, similar known scams
src/assistant.py  the AI explanation (OpenAI) with a plain fallback when no key is set
tests/            automated checks
data/             local data files (not on GitHub)
```

## Working as a team

1. Clone the repo, then make your own branch: `yourname/step-5-models`.
2. Edit only the files for your step (plus `src/` helpers you add). One file per step keeps merges clean.
3. Share data between steps through `src/state.py`. Add new keys there, not in a page.
4. Run `pytest` and click through the app before you push.
5. Push your branch and open a pull request. The leader reviews and merges into `main`.
6. After a merge, everyone runs `git pull origin main`.

**Never commit secrets.** The OpenAI key goes in `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`). That file is in `.gitignore`.

## Turning on the AI assistant (step 8)

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Paste the class OpenAI key as `OPENAI_API_KEY`. If the instructor names a model, set `OPENAI_MODEL` too.
3. Restart the app. Step 8 says "AI assistant: on".

Without a key, step 8 still works and shows a plain explanation built from the same facts. When deploying to Streamlit Community Cloud, paste the same lines into the app's **Secrets** setting instead.

## Data

EMSCAD: Vidros, Kolias, Kambourakis & Akoglu (2017), *Future Internet* 9(1), 6. Details in `data/README.md`.
