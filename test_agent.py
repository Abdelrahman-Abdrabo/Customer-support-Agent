"""Fourteen small checks that need no API key and no network."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import agent

NO_PROFILE = "Name: unknown\nAccount: unknown\nIssue: unknown"
FOUND_PROFILE = "Name: Abdelrahman\nAccount: 4471\nIssue: internet down"


def triage_reply(profile=NO_PROFILE, category="Technical", sentiment="Neutral"):
    """The five lines the triage call is asked for."""
    return f"{profile}\nCategory: {category}\nSentiment: {sentiment}"


def fake_model(
    category="Technical",
    sentiment="Neutral",
    answer="AN ANSWER",
    summary="Problem: x\nTried: y",
    profile=NO_PROFILE,
    triage=None,
):
    """A stand-in for Groq: it looks at the prompt and returns a fixed reply.

    `seen` keeps every prompt, so a test can check what the model was shown.
    """

    def value(setting, text):
        return setting(text) if callable(setting) else setting

    seen = []

    def reply(prompt):
        text = prompt.to_string()
        seen.append(text)
        if "You are the triage step" in text:
            if triage is not None:
                return AIMessage(content=value(triage, text))
            return AIMessage(
                content=triage_reply(
                    value(profile, text), value(category, text), value(sentiment, text)
                )
            )
        if "being handed to a human colleague" in text:
            return AIMessage(content=value(summary, text))
        return AIMessage(content=value(answer, text))

    model = RunnableLambda(reply)
    model.seen = seen
    return model


def conversation(*messages):
    """Turn "user"/"assistant" pairs into the history the UI and the API send."""
    return [{"role": role, "content": text} for role, text in messages]


def test_pick_label_reads_a_sentence_and_falls_back():
    # The model wrote a sentence instead of one word: still find the label.
    assert (
        agent.pick_label("The query is: Technical.", agent.CATEGORIES, "General")
        == "Technical"
    )
    assert agent.pick_label("no idea", agent.CATEGORIES, "General") == "General"


def test_route_rules():
    negative = {"query": "still broken", "history": [], "sentiment": "Negative"}

    # Three negative messages in a row: still answered by a handler.
    assert agent.route_query(
        {**negative, "negative_turns": 0, "category": "Technical"}
    ) == ("handle_technical")
    assert agent.route_query(
        {**negative, "negative_turns": 2, "category": "Technical"}
    ) == ("handle_technical")
    # The fourth in a row is handed over.
    assert agent.route_query(
        {**negative, "negative_turns": 3, "category": "Technical"}
    ) == ("escalate")
    # A neutral message never escalates, whatever the counter says.
    assert (
        agent.route_query(
            {
                "query": "ok",
                "history": [],
                "sentiment": "Neutral",
                "negative_turns": 3,
                "category": "Billing",
            }
        )
        == "handle_billing"
    )
    # Asking for a person wins over everything.
    assert (
        agent.route_query(
            {
                "query": "can I talk to a human?",
                "history": [],
                "sentiment": "Positive",
                "negative_turns": 0,
                "category": "Technical",
            }
        )
        == "escalate"
    )


def test_parse_triage_keeps_what_it_already_knows():
    previous = {"name": "Abdelrahman", "account": "4471", "issue": "internet down"}
    reply = triage_reply(NO_PROFILE, "Billing", "Neutral")

    parsed = agent.parse_triage(reply, previous)

    assert parsed["profile"] == previous  # "unknown" never overwrites a known fact
    assert parsed["category"] == "Billing"
    assert parsed["sentiment"] == "Neutral"


def test_parse_triage_reads_all_five_fields_from_a_messy_reply():
    """One call returns five things, so the parsing has to cope with a real model's formatting."""
    messy = (
        "Name: Abdelrahman\n"
        "Account number: 4471\n"
        "Issue: internet down since this morning, router restarts do not help\n"
        "**Category:** technical\n"
        "Sentiment: negative."
    )

    parsed = agent.parse_triage(messy, {})

    assert parsed["profile"] == {
        "name": "Abdelrahman",
        "account": "4471",
        "issue": "internet down since this morning, router restarts do not help",
    }
    assert parsed["category"] == "Technical"
    assert parsed["sentiment"] == "Negative"


def test_parse_triage_does_not_take_a_label_from_the_issue_line():
    reply = (
        "Name: unknown\n"
        "Account: unknown\n"
        "Issue: technical question about an invoice\n"
        "Category: Billing\n"
        "Sentiment: Neutral"
    )
    assert agent.parse_triage(reply, {})["category"] == "Billing"


def test_history_written_as_blocks_is_flattened():
    """The chat UI sends content as a list of blocks, not a plain string."""
    history = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "my name is Abdelrahman"}],
        }
    ]
    assert "Customer: my name is Abdelrahman" in agent.format_history(history)


def test_graph_uses_the_handler_for_the_category(monkeypatch):
    monkeypatch.setattr(
        agent, "_llm", fake_model(category="Technical", answer="RESTART IT")
    )
    result = agent.run_query("my wifi is down", [], agent.build_agent())
    assert result["category"] == "Technical"
    assert result["sentiment"] == "Neutral"
    assert result["response"] == "RESTART IT"
    assert result["negative_turns"] == 0


def test_two_model_calls_per_message(monkeypatch):
    """The merge is the point: triage and the reply, nothing else."""
    model = fake_model(answer="TRY THIS")
    monkeypatch.setattr(agent, "_llm", model)

    agent.run_query("my wifi is down", [], agent.build_agent())

    assert len(model.seen) == 2
    assert "You are the triage step" in model.seen[0]


def test_the_profile_reaches_the_reply_prompt(monkeypatch):
    """What he asked for: the name he gave in message one is still there later."""
    model = fake_model(profile=FOUND_PROFILE, answer="You are Abdelrahman.")
    monkeypatch.setattr(agent, "_llm", model)

    result = agent.run_query(
        "my name is Abdelrahman, account 4471", [], agent.build_agent()
    )
    assert result["profile"]["name"] == "Abdelrahman"

    reply_prompt = next(
        text for text in model.seen if "Customer: my name is Abdelrahman" in text
    )
    assert "Name: Abdelrahman" in reply_prompt


def test_the_profile_survives_sixty_turns(monkeypatch):
    """Nothing falls out: the profile is passed back each turn, the transcript is not the memory."""
    model = fake_model(
        profile=lambda text: (
            FOUND_PROFILE if "my name is Abdelrahman" in text else NO_PROFILE
        ),
        answer="Your name is Abdelrahman.",
    )
    monkeypatch.setattr(agent, "_llm", model)
    graph = agent.build_agent()

    profile, negative_turns = None, 0
    for turn in range(1, 61):
        message = (
            "my name is Abdelrahman, account 4471" if turn == 1 else f"message {turn}"
        )
        result = agent.run_query(message, [], graph, profile, negative_turns)
        profile, negative_turns = result["profile"], result["negative_turns"]

    assert profile["name"] == "Abdelrahman"
    assert profile["account"] == "4471"

    last = agent.run_query("what is my name?", [], graph, profile, negative_turns)
    assert last["response"] == "Your name is Abdelrahman."
    reply_prompt = next(
        text for text in model.seen if "Customer: what is my name?" in text
    )
    assert "Name: Abdelrahman" in reply_prompt
    assert (
        len(reply_prompt) < 3000
    )  # the prompt stays small, whatever the length of the chat


def test_four_consecutive_negative_messages_escalate_and_three_do_not(monkeypatch):
    monkeypatch.setattr(
        agent, "_llm", fake_model(sentiment="Negative", answer="TRY THIS")
    )
    graph = agent.build_agent()

    profile, count = None, 0
    for _ in range(3):
        result = agent.run_query("still broken", [], graph, profile, count)
        profile, count = result["profile"], result["negative_turns"]
        assert "human agent" not in result["response"]
    assert count == 3

    fourth = agent.run_query("still broken", [], graph, profile, count)
    assert "human agent" in fourth["response"]
    assert fourth["negative_turns"] == 4


def test_a_neutral_message_resets_the_negative_count(monkeypatch):
    monkeypatch.setattr(
        agent,
        "_llm",
        fake_model(
            sentiment=lambda text: "Negative" if "still broken" in text else "Neutral",
            answer="TRY THIS",
        ),
    )
    graph = agent.build_agent()

    profile, count = None, 0
    for _ in range(3):
        result = agent.run_query("still broken", [], graph, profile, count)
        profile, count = result["profile"], result["negative_turns"]
    assert count == 3

    calm = agent.run_query("ok thanks, one more question", [], graph, profile, count)
    assert calm["negative_turns"] == 0

    after = agent.run_query(
        "still broken", [], graph, calm["profile"], calm["negative_turns"]
    )
    assert after["negative_turns"] == 1
    assert "human agent" not in after["response"]


def test_the_handover_carries_a_summary(monkeypatch):
    monkeypatch.setattr(
        agent,
        "_llm",
        fake_model(
            sentiment="Negative",
            summary="Problem: internet down\nTried: router restart",
        ),
    )
    history = conversation(
        ("user", "my internet is down"), ("assistant", "Restart the router.")
    )
    result = agent.run_query("still down", history, agent.build_agent(), None, 3)

    assert "Problem: internet down" in result["response"]
    assert "Tried: router restart" in result["response"]
    assert "do not have to repeat yourself" in result["response"]


def test_asking_for_a_human_escalates_straight_away(monkeypatch):
    monkeypatch.setattr(
        agent, "_llm", fake_model(sentiment="Neutral", answer="NEVER USED")
    )
    result = agent.run_query("can I speak to a human", [], agent.build_agent())
    assert "human agent" in result["response"]
    assert result["response"] != "NEVER USED"
