"""HTTP API for the interview assistant web client."""

import base64
import binascii
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from uuid import uuid4

from ag_ui.core import (
    AssistantMessage,
    AudioPart,
    DataSource,
    EventType,
    MessagesSnapshotEvent,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    TextPart,
    UserMessage,
)
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langsmith.run_helpers import tracing_context
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api.artifacts import validate_data_artifacts
from api.config import settings
from api.graph import build_graph
from api.voice import (
    VoiceInputError,
    VoiceOutputError,
    synthesize_speech,
    transcribe_audio,
)

logger = logging.getLogger(__name__)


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


app = FastAPI(title="Talk With Me API", lifespan=lifespan)


class UnsupportedInputError(ValueError):
    """A valid AG-UI request contains input this agent does not support."""


def _text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, TextPart) for part in content):
        return "".join(part.text for part in content)
    raise UnsupportedInputError("This agent only supports text and inline audio input.")


def _normalize_messages(
    payload: RunAgentInput,
) -> tuple[
    list[HumanMessage | AIMessage],
    list[UserMessage | AssistantMessage],
    bool,
]:
    messages = payload.messages
    if not messages:
        raise HTTPException(status_code=422, detail="At least one message is required.")
    if not isinstance(messages[-1], UserMessage):
        raise UnsupportedInputError("The final message must be from the user.")

    graph_messages: list[HumanMessage | AIMessage] = []
    normalized_messages: list[UserMessage | AssistantMessage] = []
    transcribed_audio = False
    for index, message in enumerate(messages):
        if isinstance(message, UserMessage):
            if isinstance(message.content, list) and any(
                isinstance(part, AudioPart) for part in message.content
            ):
                if index != len(messages) - 1 or len(message.content) != 1:
                    raise UnsupportedInputError(
                        "Audio input must be the final message and contain one audio part."
                    )
                audio_part = message.content[0]
                if not isinstance(audio_part, AudioPart) or not isinstance(
                    audio_part.source, DataSource
                ):
                    raise UnsupportedInputError(
                        "Only inline audio data sources are supported."
                    )
                if not audio_part.source.mime_type.startswith("audio/"):
                    raise UnsupportedInputError("The audio input must use an audio MIME type.")
                try:
                    audio_bytes = base64.b64decode(
                        audio_part.source.value,
                        validate=True,
                    )
                except (binascii.Error, ValueError) as exc:
                    raise UnsupportedInputError(
                        "The inline audio data is not valid base64."
                    ) from exc
                if not audio_bytes or len(audio_bytes) > settings.max_voice_audio_bytes:
                    raise UnsupportedInputError(
                        "The inline audio is empty or exceeds the configured size limit."
                    )
                transcript = transcribe_audio(audio_bytes)
                transcribed_audio = True
                normalized = UserMessage(
                    id=message.id,
                    role="user",
                    content=transcript,
                )
                graph_messages.append(HumanMessage(content=transcript))
                normalized_messages.append(normalized)
                continue

            content = _text_content(message.content)
            graph_messages.append(HumanMessage(content=content))
            normalized_messages.append(
                UserMessage(id=message.id, role="user", content=content)
            )
        elif isinstance(message, AssistantMessage) and isinstance(message.content, str):
            graph_messages.append(AIMessage(content=message.content))
            normalized_messages.append(
                AssistantMessage(
                    id=message.id,
                    role="assistant",
                    content=message.content,
                )
            )
        else:
            raise UnsupportedInputError(
                "This agent supports only user and assistant text messages."
            )

    return graph_messages, normalized_messages, transcribed_audio


async def _stream_agent(
    graph,
    payload: RunAgentInput,
    encoder: EventEncoder,
) -> AsyncIterator[str]:
    def encode(event) -> str:
        return encoder.encode(event)

    yield encode(
        RunStartedEvent(
            type=EventType.RUN_STARTED,
            thread_id=payload.thread_id,
            run_id=payload.run_id,
        )
    )

    forwarded_props = payload.forwarded_props
    voice_mode = (
        isinstance(forwarded_props, dict)
        and forwarded_props.get("mode") == "Voice"
    )
    message_id = str(uuid4())
    final_message: AIMessage | None = None
    streamed_text = False
    text_message_open = False
    trace_context = (
        tracing_context(enabled=False) if voice_mode else nullcontext()
    )

    try:
        messages, normalized_messages, transcribed_audio = await run_in_threadpool(
            _normalize_messages,
            payload,
        )
        if transcribed_audio:
            yield encode(
                MessagesSnapshotEvent(
                    type=EventType.MESSAGES_SNAPSHOT,
                    messages=normalized_messages,
                )
            )

        yield encode(
            TextMessageStartEvent(
                type=EventType.TEXT_MESSAGE_START,
                message_id=message_id,
                role="assistant",
            )
        )
        text_message_open = True
        with trace_context:
            async for stream_mode, update in graph.astream(
                {"messages": messages},
                stream_mode=["custom", "updates"],
                config={"callbacks": []} if voice_mode else None,
            ):
                if stream_mode == "custom":
                    text = str(update)
                    if text:
                        streamed_text = True
                        yield encode(
                            TextMessageContentEvent(
                                type=EventType.TEXT_MESSAGE_CONTENT,
                                message_id=message_id,
                                delta=text,
                            )
                        )
                    continue

                for node_update in update.values():
                    node_messages = node_update.get("messages", [])
                    if node_messages:
                        final_message = node_messages[-1]

        if final_message is None:
            final_message = AIMessage(content="No response generated.")
        if not streamed_text:
            fallback_text = str(final_message.content)
            if fallback_text:
                yield encode(
                    TextMessageContentEvent(
                        type=EventType.TEXT_MESSAGE_CONTENT,
                        message_id=message_id,
                        delta=fallback_text,
                    )
                )
        text_message_open = False
        yield encode(
            TextMessageEndEvent(
                type=EventType.TEXT_MESSAGE_END,
                message_id=message_id,
            )
        )
        yield encode(
            RunFinishedEvent(
                type=EventType.RUN_FINISHED,
                thread_id=payload.thread_id,
                run_id=payload.run_id,
            )
        )
    except UnsupportedInputError as exc:
        if text_message_open:
            text_message_open = False
            yield encode(
                TextMessageEndEvent(
                    type=EventType.TEXT_MESSAGE_END,
                    message_id=message_id,
                )
            )
        yield encode(
            RunErrorEvent(
                type=EventType.RUN_ERROR,
                message=str(exc),
                code="UNSUPPORTED_INPUT",
            )
        )
    except VoiceInputError as exc:
        if text_message_open:
            text_message_open = False
            yield encode(
                TextMessageEndEvent(
                    type=EventType.TEXT_MESSAGE_END,
                    message_id=message_id,
                )
            )
        yield encode(
            RunErrorEvent(
                type=EventType.RUN_ERROR,
                message=str(exc),
                code="VOICE_INPUT_ERROR",
            )
        )
    except Exception:
        logger.exception("Chat stream failed")
        if text_message_open:
            text_message_open = False
            yield encode(
                TextMessageEndEvent(
                    type=EventType.TEXT_MESSAGE_END,
                    message_id=message_id,
                )
            )
        yield encode(
            RunErrorEvent(
                type=EventType.RUN_ERROR,
                message="The assistant could not complete this response. Please try again.",
            )
        )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/agent")
async def run_agent(
    payload: RunAgentInput,
    request: Request,
) -> StreamingResponse:
    if not payload.messages:
        raise HTTPException(status_code=422, detail="At least one message is required.")
    encoder = EventEncoder(accept=request.headers.get("accept"))
    return StreamingResponse(
        content=_stream_agent(request.app.state.graph, payload, encoder),
        media_type=encoder.get_content_type(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/voice/synthesize")
def voice_synthesize(payload: SynthesisRequest) -> Response:
    try:
        audio = synthesize_speech(payload.text)
    except VoiceOutputError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/wav")
