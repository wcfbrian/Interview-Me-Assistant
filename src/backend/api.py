"""HTTP API for the interview assistant web client."""

from contextlib import asynccontextmanager, nullcontext
import json
import logging
from typing import Annotated, AsyncIterator, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langsmith.run_helpers import tracing_context
from pydantic import BaseModel, Field

from src.backend.artifacts import validate_data_artifacts
from src.backend.config import settings
from src.backend.graph import build_graph
from src.backend.voice import (
    VoiceInputError,
    VoiceOutputError,
    synthesize_speech,
    transcribe_audio,
)

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    mode: Literal["Text", "Voice"]
    messages: list[ChatMessage] = Field(min_length=1)


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    validate_data_artifacts(
        settings.profile_path,
        settings.project_path,
        settings.project_bm25_index_path,
    )
    app.state.graph = build_graph()
    yield


app = FastAPI(title="Interview Me API", lifespan=lifespan)


def _sse_event(event: str, payload: dict[str, str]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_chat(
    graph,
    messages: list[HumanMessage | AIMessage],
    mode: Literal["Text", "Voice"],
) -> AsyncIterator[str]:
    final_message: AIMessage | None = None
    trace_context = (
        tracing_context(enabled=False) if mode == "Voice" else nullcontext()
    )

    try:
        with trace_context:
            async for stream_mode, update in graph.astream(
                {"messages": messages},
                stream_mode=["custom", "updates"],
                config={"callbacks": []} if mode == "Voice" else None,
            ):
                if stream_mode == "custom":
                    text = str(update)
                    yield _sse_event("token", {"text": text})
                    continue

                for node_update in update.values():
                    node_messages = node_update.get("messages", [])
                    if node_messages:
                        final_message = node_messages[-1]

        if final_message is None:
            final_message = AIMessage(content="No response generated.")
        yield _sse_event("complete", {"content": str(final_message.content)})
    except Exception:
        logger.exception("Chat stream failed")
        yield _sse_event(
            "error",
            {"message": "The assistant could not complete this response. Please try again."},
        )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
) -> StreamingResponse:
    if payload.messages[-1].role != "user":
        raise HTTPException(
            status_code=422,
            detail="The last message must be from the user.",
        )

    messages = [
        HumanMessage(content=message.content)
        if message.role == "user"
        else AIMessage(content=message.content)
        for message in payload.messages
    ]
    return StreamingResponse(
        _stream_chat(request.app.state.graph, messages, payload.mode),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/voice/transcribe")
def voice_transcribe(
    audio: Annotated[UploadFile, File()],
) -> dict[str, str]:
    try:
        audio_bytes = audio.file.read(settings.max_voice_audio_bytes + 1)
        return {"transcript": transcribe_audio(audio_bytes)}
    except VoiceInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        audio.file.close()


@app.post("/voice/synthesize")
def voice_synthesize(payload: SynthesisRequest) -> Response:
    try:
        audio = synthesize_speech(payload.text)
    except VoiceOutputError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/wav")
