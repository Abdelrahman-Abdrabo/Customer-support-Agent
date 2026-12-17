"""The support agent: one small LangGraph graph that keeps a little profile of the customer.
    
    triage -> handle_technical / handle_billing / handle_general / escalate

The first node, `triage`, is one model call that does three jobs: it updates the
profile (name, account number, issue), picks the category and scores the sentiment.
They are merged because all three read the same message and each answer is one or
two words: three separate calls would send the same text to the model three times.

The profile is the memory of the conversation. It is kept in the graph state, handed
back to the caller after every message, and put in front of every prompt, so a fact
the customer gave once is never lost and never asked for again.
"""

import logging
import re
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

import config

log = logging.getLogger(__name__)

# Who the agent works for. Change this one line to rename the company.
COMPANY = "XYZ"

# What we know about the customer. "unknown" means "not told yet".
EMPTY_PROFILE = {"name": "unknown", "account": "unknown", "issue": "unknown"}


class AgentError(Exception):
    """Something went wrong that the customer should hear about in plain words."""


class State(TypedDict):
    """What travels through the graph.

    `history` is the conversation so far and `profile` is what we already know
    about the customer. Both come from the caller: the chat UI and the API send
    the conversation and the profile they got back last time.
    """

    query: str
    history: list[dict]
    profile: dict
    negative_turns: int
    category: str
    sentiment: str
    response: str


CATEGORIES = ("Technical", "Billing", "General")
SENTIMENTS = ("Positive", "Neutral", "Negative")

# Words that mean "give me a person". Deliberately simple: a keyword check, not a model.
HUMAN_WORDS = (
    "human",
    "agent",
    "representative",
    "operator",
    "real person",
    "someone else",
    "person",
)

# --- prompts ----------------------------------------------------------------
# One triage prompt: five labelled lines, so one call gives us the profile, the
# category and the sentiment. The router reads the last two.
TRIAGE_PROMPT = ChatPromptTemplate.from_template(
    """You are the triage step of a support desk. Read the conversation and answer with exactly
five lines, nothing else:

Name: the customer's name, or unknown
Account: their account number, or unknown
Issue: their problem in one short line, or unknown
Category: Technical, Billing or General
Sentiment: Positive, Neutral or Negative

Technical means a problem using the product or service: errors, connection, login, setup.
Billing means payments, invoices, receipts, refunds, charges, subscriptions.
General means anything else.
Sentiment is about the customer's last message. Negative means frustrated, angry, upset, or
complaining about something still unresolved.

The record so far:
{profile}

Recent messages:
{history}

Customer's last message: {query}"""
)

# One reply prompt for all three handlers; the category is passed in as {kind}.
REPLY_PROMPT = ChatPromptTemplate.from_template(
    """You are a support agent for {company}, answering a {kind} question. You may name
{company}, but never invent its products, prices, policies or account details; ask for them.

What you already know about this customer:
{profile}

If the name or the account number is still unknown, ask for the missing one in this reply, in
one short sentence. Never ask again for something you already know. If the problem is vague,
ask one short question to pin it down. Answer what they asked in the same reply.

Reply in at most four sentences, or just the steps if steps are needed. No preamble, no
restating the question, no closing offer of more help.

Recent messages:
{history}

Customer: {query}"""
)

ESCALATION_PROMPT = ChatPromptTemplate.from_template(
    """You are a support agent for {company}. A customer is being handed to a human colleague.

Write exactly two lines for the handover, nothing else:
Problem: what the customer needs, in one line.
Tried: what has already been tried, in one line.

What you already know about this customer:
{profile}

Recent messages:
{history}

Their last message: {query}"""
)

ESCALATION_TEMPLATE = (
    "I'm passing this to a human agent, who will see the summary below so you do not have to "
    "repeat yourself.\n\n{summary}\n\nSomeone will follow up with you shortly."
)


# --- the model --------------------------------------------------------------
_llm = None


def get_llm() -> ChatGroq:
    """Create the Groq model once, then reuse it."""
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model=config.GROQ_MODEL,
            api_key=config.GROQ_API_KEY,
            temperature=config.TEMPERATURE,
            request_timeout=config.REQUEST_TIMEOUT,
            max_retries=config.MAX_RETRIES,
        )
    return _llm


def as_text(content) -> str:
    """Flatten a message body to text.

    The model, and sometimes the chat UI, send a list of blocks instead of a
    plain string; this turns either shape into one line of text.
    """
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "").strip()


def ask(prompt, **values) -> str:
    """Fill a prompt and return the model's answer as text."""
    try:
        message = (prompt | get_llm()).invoke(values)
    except Exception as exc:
        log.exception("model call failed")
        raise AgentError(
            "Sorry, the model did not answer. Please try again in a moment."
        ) from exc

    text = as_text(message.content)
    if not text:
        raise AgentError("Sorry, the model returned an empty answer. Please try again.")
    return text


def format_history(history: list[dict], limit: int = 6) -> str:
    """The last few messages as plain lines, oldest first.

    Facts do not live here: they live in the profile, which is never trimmed.
    This is only what was just said, so a follow-up like "yes, I tried that"
    still makes sense.
    """
    if not history:
        return "(this is the first message)"

    lines = []
    for message in history[-limit:]:
        text = as_text(message.get("content"))
        if not text:
            log.warning("history entry with no text, role=%r", message.get("role"))
            continue
        who = "Customer" if message.get("role") == "user" else "Agent"
        lines.append(f"{who}: {text}")
    return "\n".join(lines) or "(the recent messages had no text)"


def format_profile(profile: dict) -> str:
    """The profile as three lines, the way the prompts show it."""
    profile = {**EMPTY_PROFILE, **(profile or {})}
    return (
        f"Name: {profile['name']}\n"
        f"Account: {profile['account']}\n"
        f"Issue: {profile['issue']}"
    )


def line_value(reply: str, label: str) -> str:
    """What the model wrote after "Label:" on its own line, or "" if it did not use that line."""
    for line in reply.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower().strip("*_ ")
        if key.startswith("account"):
            key = "account"
        if key == label:
            return value.strip()
    return ""


def pick_label(reply: str, options: tuple[str, ...], default: str) -> str:
    """Return the first known label found in the reply, otherwise the default.

    The model is asked for one word but sometimes writes a sentence, for example
    "The query can be categorized as: Technical."
    """
    for option in options:
        if option.lower() in reply.lower():
            return option
    log.warning("unexpected reply %r, using %r", reply[:80], default)
    return default


def parse_triage(reply: str, previous: dict) -> dict:
    """Read the labelled lines into the profile, the category and the sentiment.

    "unknown" never replaces something we already know, so a fact the customer has
    given once is kept for the rest of the conversation. The category and sentiment
    are read from their own line when the model used one, and from the whole reply
    when it wrote a sentence instead.
    """
    profile = {**EMPTY_PROFILE, **(previous or {})}
    for key in ("name", "account", "issue"):
        value = line_value(reply, key)
        if value and value.lower() != "unknown":
            profile[key] = value

    return {
        "profile": profile,
        "category": pick_label(
            line_value(reply, "category") or reply, CATEGORIES, "General"
        ),
        "sentiment": pick_label(
            line_value(reply, "sentiment") or reply, SENTIMENTS, "Neutral"
        ),
    }


# --- nodes ------------------------------------------------------------------
def triage(state: State) -> dict:
    """One model call: update the profile, pick the category, score the sentiment."""
    reply = ask(
        TRIAGE_PROMPT,
        profile=format_profile(state["profile"]),
        history=format_history(state["history"]),
        query=state["query"],
    )
    return parse_triage(reply, state["profile"])


def write_reply(kind: str, state: State) -> str:
    """One customer-facing answer, with the profile and the last few messages."""
    return ask(
        REPLY_PROMPT,
        company=COMPANY,
        kind=kind,
        profile=format_profile(state["profile"]),
        history=format_history(state["history"]),
        query=state["query"],
    )


def handle_technical(state: State) -> dict:
    return {"response": write_reply("technical", state)}


def handle_billing(state: State) -> dict:
    return {"response": write_reply("billing", state)}


def handle_general(state: State) -> dict:
    return {"response": write_reply("general", state)}


def escalate(state: State) -> dict:
    """Hand the conversation to a person, with a summary of what happened."""
    log.warning("escalating to a human: %s", state["query"][:80])
    summary = ask(
        ESCALATION_PROMPT,
        company=COMPANY,
        profile=format_profile(state["profile"]),
        history=format_history(state["history"]),
        query=state["query"],
    )
    return {"response": ESCALATION_TEMPLATE.format(summary=summary)}


# --- routing ----------------------------------------------------------------
def wants_human(query: str) -> bool:
    """True if the customer is asking for a person."""
    text = query.lower()
    return any(re.search(rf"\b{word}\b", text) for word in HUMAN_WORDS)


def route_query(state: State) -> str:
    """Choose the next node. Three plain rules, in this order:

    1. The customer asked for a person: escalate now.
    2. This message is negative and makes it NEGATIVE_TURNS_BEFORE_ESCALATION in a row: escalate.
    3. Otherwise a handler answers, chosen by the category.
    """
    if wants_human(state["query"]):
        return "escalate"

    negative_in_a_row = state["negative_turns"] + 1
    if (
        state["sentiment"] == "Negative"
        and negative_in_a_row >= config.NEGATIVE_TURNS_BEFORE_ESCALATION
    ):
        return "escalate"

    return {
        "Technical": "handle_technical",
        "Billing": "handle_billing",
    }.get(state["category"], "handle_general")


# --- the graph --------------------------------------------------------------
def build_agent():
    """Wire the nodes together and compile the graph."""
    workflow = StateGraph(State)

    workflow.add_node("triage", triage)
    workflow.add_node("handle_technical", handle_technical)
    workflow.add_node("handle_billing", handle_billing)
    workflow.add_node("handle_general", handle_general)
    workflow.add_node("escalate", escalate)

    workflow.add_edge(START, "triage")
    workflow.add_conditional_edges(
        "triage",
        route_query,
        ["handle_technical", "handle_billing", "handle_general", "escalate"],
    )
    for node in ("handle_technical", "handle_billing", "handle_general", "escalate"):
        workflow.add_edge(node, END)

    return workflow.compile()


def run_query(
    message: str,
    history: list[dict],
    agent,
    profile: dict | None = None,
    negative_turns: int = 0,
) -> dict:
    """Run one customer message.

    `profile` and `negative_turns` are what the caller got back last time; pass
    them in so the agent keeps what it learned. The result carries the updated
    profile and counter, ready to be passed back with the next message.
    """
    message = (message or "").strip()
    if not message:
        raise AgentError("Please enter a question.")

    profile = {**EMPTY_PROFILE, **(profile or {})}
    log.info("handling a message (%d characters)", len(message))

    final = agent.invoke(
        {
            "query": message,
            "history": history,
            "profile": profile,
            "negative_turns": negative_turns,
        }
    )

    # Up on a negative message, back to zero on anything else.
    if final["sentiment"] == "Negative":
        new_negative_turns = negative_turns + 1
    else:
        new_negative_turns = 0

    log.info(
        "category=%s sentiment=%s negative_in_a_row=%s",
        final["category"],
        final["sentiment"],
        new_negative_turns,
    )
    return {
        "category": final["category"],
        "sentiment": final["sentiment"],
        "response": final["response"],
        "profile": final["profile"],
        "negative_turns": new_negative_turns,
    }
