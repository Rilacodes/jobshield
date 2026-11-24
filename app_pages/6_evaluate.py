"""Step 6: Evaluate. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=6,
    title='Evaluate',
    owner='Modeling',
    goal='Compare models on the test set and choose a cutoff by cost.',
    todo=[
        'AUC, recall, precision; ROC curve; confusion matrix',
        'Cost slider: cost of a missed scam vs. a flagged real job, and the cutoff that minimizes it',
        'Results on the hand-built 2026 stress-test set',
    ],
)
