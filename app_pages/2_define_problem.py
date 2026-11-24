"""Step 2: Define problem. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=2,
    title='Define problem',
    owner='Leader',
    goal='Choose the target column and show why class imbalance matters.',
    todo=[
        'Select the target column (default `fraudulent`) and save it with `state`',
        'Show the class balance and explain why a 95% accuracy can mean the model catches no scams',
        'Short plain-language description of what the model will predict',
    ],
)
