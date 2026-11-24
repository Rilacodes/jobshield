"""Step 5: Model & tune. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=5,
    title='Model & tune',
    owner='Modeling',
    goal='Train and tune several models with cross-validation.',
    todo=[
        'LASSO logistic regression, random forest, gradient boosting, small neural network',
        'Tune each by cross-validation on the training set (explain each knob in plain words)',
        'Class weights for the imbalance',
        'Save fitted models with `state` for steps 6-8',
    ],
)
