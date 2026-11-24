"""Step 3: Explore. Starter page; replace the placeholder with the real step."""

from src import ui

ui.placeholder(
    step=3,
    title='Explore',
    owner='Data and NLP',
    goal='Show which posting traits go with scams, plus national job-scam trends.',
    todo=[
        'Scam rate by missing company logo, missing salary, remote work, industry and employment type',
        'Text length and word clouds for scam vs. real postings',
        'Scam-type topics (topic modeling)',
        'FTC Consumer Sentinel trend chart (job scams nationally and in Kansas)',
    ],
)
