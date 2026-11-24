"""Step 8: Check a posting. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=8,
    title='Check a posting',
    owner='Explain and assistant',
    goal='Paste a posting or recruiter message and get a scam-risk verdict.',
    todo=[
        'Text box for a posting or message',
        'Trust score 0-100 with Low / Medium / High tiers and the top 3 reasons',
        'AI assistant explanation in plain language (OpenAI API key from secrets, never in code)',
        'Semantic similarity to known scams',
    ],
)
