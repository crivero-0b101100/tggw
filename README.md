# Telegram Bot Backend (LangGraph + OpenAI)

This is a minimal Telegram bot backend that routes every user message through a LangGraph agent node backed by OpenAI.

## Requirements

- Python 3.10+
- A Telegram bot token from BotFather
- An OpenAI API key

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set:

- `TELEGRAM_BOT_TOKEN`
- `OPENAI_API_KEY`
- `OPENAI_MODEL` (default: `gpt-5.3-codex`)

## Run

```bash
python main.py
```

The bot will respond to any text message by calling the OpenAI model via a LangGraph agent node.

## Notes

- The graph is intentionally simple: `START -> agent -> END`.
- For production, add retries, logging, and rate limiting.
