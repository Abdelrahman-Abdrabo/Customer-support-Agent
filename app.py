"""One process, one port: a JSON API and the chat UI on the same FastAPI app.

    POST /chat    {"messages": [{"role": "user", "content": "..."}],
                   "profile": {...}, "negative_turns": 0}
                  -> {"category": ..., "sentiment": ..., "response": ...,
                      "profile": {...}, "negative_turns": 0}
    GET  /health  ->  {"status": "ok", "configured": true}
    GET  /        the Gradio chat UI
    GET  /docs    FastAPI's own documentation

Both surfaces send the whole conversation to the same agent. The `profile` and
`negative_turns` the API returns are what the agent remembered; send them back
with the next message so it keeps them. The chat UI does that for you, in a
Gradio State.

Run it with `python app.py`, or with uvicorn (that is what the Dockerfile does).
"""

import logging

import gradio as gr
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from agent import AgentError, build_agent, run_query

config.setup_logging()
log = logging.getLogger(__name__)

# Checked once at start-up so a missing key is reported in the log immediately,
# instead of failing inside the first request.
PROBLEM = config.check_settings()
if PROBLEM:
    log.error(PROBLEM)

agent = build_agent()

app = FastAPI(
    title="Customer Support Agent",
    description="Categorise a customer message, score its sentiment and answer it.",
)


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    # Optional: what the agent knew after the previous message.
    profile: dict = Field(default_factory=dict)
    negative_turns: int = 0


class ChatResponse(BaseModel):
    category: str | None
    sentiment: str | None
    response: str
    profile: dict
    negative_turns: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "configured": PROBLEM is None}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer the last message, in the context of the messages before it."""
    if PROBLEM:
        raise HTTPException(status_code=503, detail=PROBLEM)
    if not request.messages:
        raise HTTPException(status_code=400, detail="Send at least one message.")
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400, detail="The last message must be from the user."
        )

    history = [message.model_dump() for message in request.messages[:-1]]
    try:
        result = run_query(
            request.messages[-1].content,
            history,
            agent,
            request.profile,
            request.negative_turns,
        )
    except AgentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(**result)


# --- the chat UI ------------------------------------------------------------
def answer(message: str, history: list[dict], session: dict) -> tuple[str, dict]:
    """Gradio calls this with the new message, the conversation so far, and the session."""
    if PROBLEM:
        return PROBLEM, session
    try:
        result = run_query(
            message,
            history,
            agent,
            session.get("profile"),
            session.get("negative_turns", 0),
        )
    except AgentError as exc:
        return str(exc), session

    # The customer reads the reply; the two labels sit underneath it in small text.
    reply = (
        f"{result['response']}\n\n"
        f"*Category: {result['category']} - Sentiment: {result['sentiment']}*"
    )
    return reply, {
        "profile": result["profile"],
        "negative_turns": result["negative_turns"],
    }


with gr.Blocks(title="Customer Support Assistant") as ui:
    # The session keeps the profile and the negative counter between messages. It is
    # created here, inside the Blocks, so the chat does not show it as an extra input.
    session = gr.State({"profile": {}, "negative_turns": 0})
    gr.ChatInterface(
        fn=answer,
        additional_inputs=[session],
        additional_outputs=[session],
        title="Customer Support Assistant",
        description=(
            "Describe your problem and keep replying until it is solved. The system analyzes "
            "sentiment and routes you to the appropriate support channel."
        ),
        examples=[
            [
                "My internet connection is gone and it's not working, can you help me?",
                None,
            ],
            ["where can i find my receipt", None],
            [
                (
                    "I have been charged twice this month and nobody has answered me. "
                    "This is unacceptable."
                ),
                None,
            ],
        ],
        flagging_mode="never",
    )


# Mounting the UI at "/" keeps the API routes above working and puts the chat on
# the front page of the same port.
app = gr.mount_gradio_app(app, ui, path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.HOST, port=config.PORT)
