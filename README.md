# JobShield 🛡️

Is this job real? JobShield helps career advisors (and anyone job hunting) catch fake job postings before someone sends a scammer their bank details.

Paste in a posting and you get a trust score out of 100, the reasons behind it, and the scam warning signs it matches. The app also walks you through how we built the model, one step at a time, so you don't need a stats degree to follow along.

**Try it: https://isthisjobreal.streamlit.app/**
It's on free hosting, so if it's asleep, click the wake-up button and give it about 30 seconds.

BSAN 750 final group project, Fall 2026.

## Test it in 5 minutes

You don't need to install anything. Open the link above and follow the sidebar from top to bottom.

1. **Upload.** Click **Load the EMSCAD sample** (17,880 postings, already in the repo). For a faster run, choose **Upload my own CSV** and upload [`sample_data/jobshield_test_sample.csv`](sample_data/jobshield_test_sample.csv), a 2,000-posting sample with 100 scams.
2. **Define problem.** Keep the target as `fraudulent` and the scam value as `1`.
3. **Explore.** Look at how fake postings differ: missing logos, missing company profiles, scam phrases.
4. **Prepare.** Keep the default settings (all three feature groups on, including **Words (TF-IDF)**) and click **Prepare data**.
5. **Model & tune.** Choose **Quick** and **3** folds, then click **Train and tune**. On the full sample this takes a few minutes on the free server; the cats keep you company.
6. **Evaluate.** Compare the models on the test postings, then look at the cutoff and the cost comparison. The default costs are $2,000 per missed scam and $100 per flagged real job; change them to see the cutoff move.
7. **Interpret.** See which warning signs the model relies on, then click **Run the bootstrap** to check whether they are stable.
8. **Check a posting.** Click **Try a suspicious sample**, then **Check this posting**. Read the trust score, the reasons and the FTC/BBB warning signs, then ask Mochico a follow-up question, such as *"What should I reply to them?"*. Click **Try a typical sample** to see a low-risk result.

If the app is asleep, click the wake-up button and wait about 30 seconds. If a step looks empty after the app restarts, start again from step 1: the app keeps your work only while the page is open.

## Meet Mochico 🐱

Mochico is JobShield's cat. Mochico keeps you company while things load, reacts to every result (yes, there's a ghost for the really fake ones), and is the AI assistant in step 8 who explains the result and answers your questions about it.

The name is derived from my cat **Mochi** and Hanah's dog **Coco**. Half cat, half dog, all scam-detecting.

<table>
  <tr>
    <td align="center"><img src="assets/readme/mochi.jpg" alt="Mochi the cat, wearing a blue scarf" width="220"><br><b>Mochi</b> 🐱</td>
    <td align="center"><img src="assets/readme/coco.jpg" alt="Coco the dog, with her toy lamb" width="220"><br><b>Coco</b> 🐶</td>
  </tr>
</table>

## What each step does

1. **Upload.** Load the EMSCAD sample (17,880 real postings) or your own CSV, and get a quick look at what's inside.
2. **Define problem.** Pick what counts as a scam. Only about 5% of postings are fake, so a model that says "real" every time looks 95% accurate and catches zero scams. This step shows why that's a trap.
3. **Explore.** See how fake postings differ before any model gets involved: missing logos, missing company profiles, suspicious phrases, length.
4. **Prepare.** Lock away a test set first, then turn postings into features: red flags, categories and the words themselves. Nothing is learned from the test set, so there's no cheating.
5. **Model & tune.** Train four models (LASSO logistic regression, random forest, XGBoost and a neural network) and tune each with cross-validation.
6. **Evaluate.** The final exam. Each model meets postings it has never seen, and you choose a cutoff based on what a missed scam costs compared with a false alarm.
7. **Interpret.** Find out which warning signs the model actually relies on, and whether they hold up when the data is resampled.
8. **Check a posting.** Paste a posting or a recruiter message and get the verdict, the receipts and a plain-English explanation from the AI assistant. Yes, in Gen Z wording, with a cat.

## The machine learning workflow at a glance

| Part of the workflow | What JobShield does |
|---|---|
| Problem | Binary classification: is a posting fraudulent (1) or real (0)? Only about 5% are fake, so the classes are imbalanced. |
| Train/test split | 20% of postings are held out as a test set before anything is learned, stratified by the label. Copies of the same posting stay on the same side, so the model is never tested on a posting it has effectively seen. |
| Features | Red flags (no logo, no company profile, scam phrases, pressure words), category dummies, and TF-IDF word features. The scaler and word list are fit on training postings only. |
| Models | LASSO logistic regression, random forest, gradient boosting (XGBoost) and a neural network (multilayer perceptron). Because scams are rare, LASSO, random forest and XGBoost weight them more heavily during training; the network has no class weights, and step 6 handles the imbalance through the cutoff. |
| Tuning | Grid search with k-fold cross-validation (3 or 5 folds) on the training postings, scored by AUC. |
| Evaluation | AUC, PR AUC and log loss on the untouched test set, compared with the CV AUC to spot overfitting. |
| Cutoff | Chosen to minimize expected cost (missed scams vs. false flags), using out-of-fold predictions on the training postings, so the test set stays untouched. |
| Interpretation | Permutation importance (how much test AUC drops when a feature is scrambled), LASSO coefficients with direction, and bootstrap stability of the selected red flags. |
| Use | Step 8 scores one posting, explains the result, and checks it against FTC and BBB warning signs. The AI assistant (OpenAI) explains the facts the model computed; it doesn't make the risk call itself. |

Results are risk indicators, not verdicts.

## Run it yourself

You'll need Python 3.10 or newer. The EMSCAD sample comes with the repo, so there's nothing extra to download.

```bash
pip install -r requirements.txt
streamlit run app.py
```

On a Mac, XGBoost also needs `brew install libomp`. Without it, the app still runs and simply hides the gradient boosting model.

To run the tests:

```bash
pytest
```

## Turning on the AI assistant (step 8)

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Add your OpenAI key as `OPENAI_API_KEY`. If you want a different model, set `OPENAI_MODEL` too.
3. Restart the app. Step 8 now writes its explanation with AI.

No key? Step 8 still works. It just writes the explanation without AI, from the same facts. On Streamlit Cloud, paste the same lines into the app's **Secrets** setting.

**Please don't commit the key.** `secrets.toml` is already in `.gitignore` for exactly this reason.

## Where things live

```
app.py            starts the app and builds the sidebar
app_pages/        one file per step (1_upload.py ... 8_check_posting.py)
src/state.py      how the steps pass data to each other
src/data.py       loading and summarizing data
src/features.py   turns postings into features (step 8 reuses it)
src/models.py     the four models and their tuning
src/evaluate.py   test scores and choosing the cutoff
src/interpret.py  which features matter
src/check.py      scoring a single posting and spotting warning signs
src/assistant.py  the AI explanation, with a fallback when there's no key
src/ui.py         shared page pieces (and the Gen Z wording)
src/cats.py       Mochico and friends. Every wait gets a cat.
tests/            automated checks
```

## Working on it as a team

1. Make your own branch, like `yourname/step-5-models`. Never work on `main`.
2. Stick to the files for your step so merges stay painless.
3. Pass data between steps through `src/state.py`, not straight from one page to another.
4. Run `pytest` and click through the app before you push.
5. Open a pull request. The leader reviews and merges it.
6. After a merge, everyone runs `git pull origin main`.

## Data

- `data/fake_job_postings.csv.gz`: the full EMSCAD sample (17,880 postings, 866 scams). Step 1 loads it with one click.
- `sample_data/jobshield_test_sample.csv`: a smaller random sample of 2,000 postings (100 scams, 1,900 real) for quick tests through **Upload my own CSV**. Any CSV with the same columns and a `fraudulent` column works.

EMSCAD: Vidros, Kolias, Kambourakis & Akoglu (2017), *Future Internet* 9(1), 6. More in `data/README.md`.

## Cat art

The cat illustrations are by [@awakekid](https://www.instagram.com/awakekid/). We use them for a class project only.
