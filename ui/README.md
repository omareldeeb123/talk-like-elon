# UI — how to run

1. Put the public URL of the API (Codespaces port 8000, visibility **Public**) in `ui/config.js`.
2. From the repository root: `python -m http.server 5500 --directory ui`
3. Open <http://localhost:5500>.

Plain HTML/CSS/JavaScript, no build step. The page calls `POST {API_URL}/chat` directly from the
browser (CORS is enabled in `app/main.py`), lets you set `max_new_tokens` and `temperature`, and shows
the answer with its `latency_ms`. Network failures and API errors (including 422 validation errors) are
shown in a red message box. Every answer is labelled as an AI-generated imitation.
