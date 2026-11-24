# Instructions for AI coding agents (Codex, Claude Code, Cursor)

This is JobShield, a Streamlit app for a team class project. Several students work on it in parallel, each with their own agent.

- Each step lives in its own file in `app_pages/`. Only change the step file(s) the user is working on, plus new helpers in `src/`.
- Share data between steps only through `src/state.py`. Add new keys and helpers there.
- Keep data logic in `src/` without Streamlit imports, so it can be tested, and add tests in `tests/`.
- Run `pytest` before saying a change is done, and start the app to check the page works.
- Never commit secrets (`.env`, `.streamlit/secrets.toml`) or data files in `data/`.
- Work on a branch named `<initials>/<task>`, never directly on `main`.
- Explain changes in plain language; the users are learning.
