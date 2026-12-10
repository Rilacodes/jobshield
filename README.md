# JobShield 🛡️

Is this job real? JobShield helps career advisors (and anyone job hunting) catch fake job postings before someone sends a scammer their bank details.

Paste in a posting and you get a trust score out of 100, the reasons behind it, and the scam warning signs it matches. The app also walks you through how we built the model, one step at a time, so you don't need a stats degree to follow along.

**Try it: https://isthisjobreal.streamlit.app/**
It's on free hosting, so if it's asleep, click the wake-up button and give it about 30 seconds.

BSAN 750 final group project, Fall 2026.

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

## Run it yourself

You'll need Python 3.10 or newer. The EMSCAD sample comes with the repo, so there's nothing extra to download.

```bash
pip install -r requirements.txt
streamlit run app.py
```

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

EMSCAD: Vidros, Kolias, Kambourakis & Akoglu (2017), *Future Internet* 9(1), 6. More in `data/README.md`.

## Cat art

The cat illustrations are by [@awakekid](https://www.instagram.com/awakekid/). We use them for a class project only.
