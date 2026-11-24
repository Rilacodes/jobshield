"""Step 4: Prepare. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=4,
    title='Prepare',
    owner='Data and NLP',
    goal='Turn postings into model-ready features without leaking test data.',
    todo=[
        'Drop ID columns; train/test split first',
        'Dummy variables for categorical columns',
        'TF-IDF on text; NLP features: pressure-tactic score, named entities (emails, phones, chat apps), readability',
        'Scaler and TF-IDF fit on the training set only',
    ],
)
