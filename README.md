# Customer Support Agent

A support agent you can talk to. Each message is sorted into a category, its sentiment is scored, and it gets an answer from the matching support channel. The agent keeps a short profile of the customer, so it remembers a name or an account number for the whole conversation, and it hands the customer to a human after four unhappy messages in a row.

Built with LangGraph (the flow), LangChain and Groq (the model), Gradio (the chat UI) and FastAPI (the JSON API). One process, one port: the chat is at `/`, the API at `/chat`, and FastAPI's documentation at `/docs`.

![Agent Flow](support-agent-flow.png)

## The files

| File | What it does |
| --- | --- |
| `config.py` | Reads the environment (and `.env`), sets up logging, checks for a missing key, holds `NEGATIVE_TURNS_BEFORE_ESCALATION`. |
| `agent.py` | The prompts, the profile, the graph nodes, the routing rules, and `run_query()`. |
| `app.py` | FastAPI with `POST /chat` and `GET /health`, with the Gradio chat mounted at `/`. |
| `test_agent.py` | Fourteen tests that need no API key and no network. |
| `requirements.txt` | Pinned dependencies. |

## Run it locally

Needs Python 3.11 or newer and a Groq API key ([console.groq.com/keys](https://console.groq.com/keys)).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then put your key in GROQ_API_KEY
python app.py
```

Open <http://localhost:7860> for the chat, or <http://localhost:7860/docs> for the API.
If the key is missing, the log says so at start-up and both the chat and the API return that message instead of a stack trace.

## Call the API

The API takes the whole conversation, in the same shape the chat UI keeps: a list of
`{"role": "user" | "assistant", "content": "..."}`. The last message must be from the user.

```bash
curl -s http://localhost:7860/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hi, my name is Abdelrahman, my internet is down"}]}'
```

```json
{
  "category": "Technical",
  "sentiment": "Neutral",
  "response": "Sorry about that. What is your account number?",
  "profile": {"name": "Abdelrahman", "account": "unknown", "issue": "internet down"},
  "negative_turns": 0
}
```

`profile` is what the agent remembered and `negative_turns` is how many negative messages there
have been in a row. Send both back with the next message and the agent keeps them:

```bash
curl -s http://localhost:7860/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [
        {"role": "user", "content": "Hi, my name is Abdelrahman, my internet is down"},
        {"role": "assistant", "content": "What is your account number?"},
        {"role": "user", "content": "4471. It is still down and nothing works."}
      ],
      "profile": {"name": "Abdelrahman", "account": "unknown", "issue": "internet down"},
      "negative_turns": 0}'
```

Leave `profile` and `negative_turns` out and the agent starts from nothing. The chat UI does this for you, in a Gradio State.

Health check:

```bash
curl -s http://localhost:7860/health
# {"status":"ok","configured":true}
```

## Run it with Docker

```bash
cp .env.example .env    # fill in GROQ_API_KEY
docker compose up --build
```

Or without Compose:

```bash
docker build -t customer-support-agent:1.0.0 .
docker run --rm -p 7860:7860 --env-file .env customer-support-agent:1.0.0
```

The image runs as a non-root user and has a health check on `/health`. `.env` is read at runtime and never copied into the image.

## Environment variables

| Variable | Required | Default | What it does |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | yes | none | Groq API key. Never commit it. |
| `GROQ_MODEL` | no | `openai/gpt-oss-20b` | Model id from the [Groq model list](https://console.groq.com/docs/models). |
| `LLM_TEMPERATURE` | no | `0` | 0 keeps classification and answers repeatable. |
| `LLM_REQUEST_TIMEOUT` | no | `30` | Seconds to wait for one model call. |
| `LLM_MAX_RETRIES` | no | `2` | Retries for a failed model call. |
| `LOG_LEVEL` | no | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `HOST` | no | `0.0.0.0` | Address the server listens on. Use `127.0.0.1` to keep it local. |
| `PORT` | no | `7860` | Port for the chat, the API and `/docs`. |

Two settings live in `config.py` rather than the environment, because they are code decisions
rather than deployment ones: `NEGATIVE_TURNS_BEFORE_ESCALATION = 4` and `COMPANY = "XYZ"` (in `agent.py`).

Model ids get retired by providers. If `GROQ_MODEL` starts returning a model-not-found error, pick a current id from the Groq docs; nothing else has to change.

## How it works

```
triage -> handle_technical / handle_billing / handle_general / escalate
```

1. `triage` is one model call that does three jobs: it updates the customer profile, picks the
   category (Technical, Billing or General) and scores the sentiment (Positive, Neutral or Negative). They are merged because all three read the same message and each answer is one or two words; three separate calls would send the same text to the model three times.
2. `route_query` decides who answers, with three rules in this order:
   - The customer asked for a person (the words "human", "agent", "representative", "operator"...): escalate now.
   - This message is negative and makes it `NEGATIVE_TURNS_BEFORE_ESCALATION` negative messages in a row: escalate.
   - Otherwise a handler answers, chosen by the category.
3. `escalate` asks the model for two lines, `Problem:` and `Tried:`, and shows them to the
   customer with the handover message, so the human does not start from zero.

The negative count is consecutive: a neutral or positive message puts it back to zero, so `4` means four unhappy messages in a row, not four spread over the conversation.

### What the agent remembers

The profile is three facts: `name`, `account` and a one-line `issue`. The `triage` node asks
the model to update it from the conversation on every message, `parse_triage()` keeps anything it already knew (a line that says "unknown" never overwrites a known fact), and the result is stored in the graph state and printed at the top of every prompt. So a detail the customer gave once is never trimmed away and never asked for twice.

The profile travels with the conversation: `run_query()` returns it, the API returns it in the response, the chat keeps it in a Gradio State, and the next call passes it back. The conversation itself is only used for the flow of the last six messages, so a long chat does not make the prompts grow.

If the agent forgets something, look at `format_profile()`, `parse_triage()` and `triage()` in `agent.py`.

Two model calls per customer message: `triage`, then the reply. A third one (`escalate`) only when the conversation is actually handed to a human.

### How the replies are written

The reply prompt gets the profile and the last six messages, and asks the agent to:

- answer what the customer asked, in at most four sentences, or just the steps if steps are needed, with no preamble, no restating of the question and no closing offer of more help;
- ask for a missing name or account number in one short sentence, and never ask for something it already knows;
- name the company it works for, XYZ (`COMPANY` at the top of `agent.py`), without inventing XYZ's products, prices, policies or account details.

The model is asked for one word in the two classification steps, but it sometimes writes a sentence instead ("The query can be categorized as: Technical."). `pick_label()` looks for the
first known label inside the reply, so a chatty model still routes correctly.

## Tests

```bash
pip install pytest
pytest
```

`test_agent.py` covers the parsing of the five triage lines (including a messy reply), the routing rules, the profile (it survives 60 turns and reaches the prompt), two model calls per message, four consecutive negative messages escalating while three do not, a neutral message resetting the count, the "asked for a human" path, and the handover summary. No API key or network needed.
