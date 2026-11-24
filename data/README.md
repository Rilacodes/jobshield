# Data

Data files are kept out of GitHub by `.gitignore`. Put them in this folder on your own computer.

## EMSCAD sample (needed for "Use the EMSCAD sample" in step 1)

Save the file here as **`data/fake_job_postings.csv`**.

- **What it is:** the Employment Scam Aegean Dataset. It has 17,880 real job postings from 2012–2014; 866 (4.8%) are labeled `fraudulent = 1`.
- **Where to get it:** the original release by the University of the Aegean's Laboratory of Information & Communication Systems Security. A copy is also on Kaggle as "Real / Fake Job Posting Prediction" (file `fake_job_postings.csv`).
- **Cite:** Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset. *Future Internet*, 9(1), 6.

## Other data planned

- **FTC Consumer Sentinel** aggregate job-scam reports (ftc.gov/exploredata), for step 3.
- **2026 stress-test set**: 30–50 recent scam examples from FTC, BBB and ITRC alerts plus 30–50 real postings copied from employer career pages. Use it for testing only, never for training.

The final submission needs example data in the repo. Before the deadline, the team will decide on a small sample file and remove it from `.gitignore`.
