"""Step 7: Interpret. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=7,
    title='Interpret',
    owner='Explain and assistant',
    goal='Show which red flags drive the predictions, and how stable they are.',
    todo=[
        'SHAP explanations',
        'LASSO coefficients as a red-flag list',
        'Bootstrap selection frequency',
        'Reminder: importance is not causation',
    ],
)
