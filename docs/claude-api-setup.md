# Claude API setup

How to connect the RAG system to Claude (Haiku 5.5) and check that it works before running the eval.

**Never paste your key into a chat, an issue or a commit.** Edit the files in your own editor.

## Step 1: Add the key and a spend limit

**1a. Create an API key**
1. Go to **https://platform.claude.com** and sign in or create an account.
2. Open **Billing** and add credits. $5 is plenty, since one eval run costs about 3 cents. The API won't answer until there are credits.
3. Open **API Keys**, click **Create Key**, name it (e.g. `finance-rag`) and copy it. It starts with `sk-ant-`, and it's shown only once.

**1b. Add it to `.env`.** Open `.env` at the repo root in your editor and add this line:
```
ANTHROPIC_API_KEY=sk-ant-...your-key...
```
- No spaces around `=` (Docker's parser rejects them) and no quotes.
- You can delete the `GROQ_API_KEY` line, or keep it for the `fix-ingestion-tests-ci` branch.
- `.env` is already in `.gitignore`, so it won't be committed.

**1c. Add a placeholder to `.env.example`.** This file *is* committed, so put in only a fake value:
```
ANTHROPIC_API_KEY=your-anthropic-api-key
```

**1d. Set a spend limit.** Go to **https://platform.claude.com/spending/spend-limits**, click **Set limit** and enter e.g. `5`. Once you reach it, requests stop instead of charging you more.

The app reads the key from `.env`. The `ant auth login` browser sign-in doesn't apply here, because `generation.py` checks for `ANTHROPIC_API_KEY` specifically.

## Step 2: Confirm Claude works

**2a. Check the key is in place without displaying it:**
```bash
grep -c '^ANTHROPIC_API_KEY=sk-ant-' .env
```
It should print `1`. If it prints `0`, check the spelling, spaces and quotes.

**2b. Ask one real question.** Qdrant must be running (`docker start qdrant`). Then run:
```bash
git switch claude-llm && .venv/bin/python pipeline.py
```
This starts the API and sends a sample question ("Which product category had the largest revenue?"). It takes about 30 seconds while the models load. Success looks like this:
```json
"answer": "iPhone had the largest revenue ... [1]",
"citations": [ { "chunk_id": "aapl_10-k_2025_..." } ],
"abstained": false
```
Then press **Ctrl+C** to stop the server.

**If it fails:**

| Error | Fix |
|---|---|
| `ANTHROPIC_API_KEY is not set` | The key isn't in `.env` (see 2a) |
| `authentication_error` | The key was copied incorrectly |
| `credit balance is too low` | Add credits under Billing |
| `Cannot reach Qdrant` | Run `docker start qdrant` |
