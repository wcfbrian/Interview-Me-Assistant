# Next.js UI Replacement Design

## Intent

Replace the Streamlit interface with a more polished, flexible website while
preserving the interview assistant's existing text, voice, streaming, and
evidence-grounded behavior. The intended audience is mixed, but the first
release should provide one shared chat experience rather than role-specific
flows.

## Goals

- Build a responsive Next.js chat interface with a calm, professional visual
  style, a light default theme, and a dark-theme option.
- Keep the chat as the primary and only product workflow. Use the centered
  layout selected in the visual mockup discussion.
- Show a concise welcome and suggested starter questions before the first turn.
- Preserve Text/Voice mode selection, typed input in either mode, streamed
  answers, voice transcription, synthesized replies, and visible retry/error
  states.
- Keep Python graph, retrieval, and voice behavior as the source of truth behind
  a FastAPI HTTP API.
- Run the Next.js web app, Python API, and optional GPU TTS service through
  Docker Compose. Text mode must not require the TTS service or a GPU.

## Non-goals

- User accounts, durable conversation history, or saved conversations.
- Role-specific dashboards, separate onboarding, or new product sections.
- Rewriting LangGraph, retrieval, or voice behavior in TypeScript.
- Cloud hosting in the first release.
- Introducing new resume, project, or profile upload controls.

## Anti-goals

- Losing current assistant routing, evidence, or follow-up behavior while
  changing the presentation layer.
- Replacing incremental responses with a blocking full-response wait.
- Making voice mode necessary for text chat to start or work.
- Hiding API, transcription, or speech-generation errors behind a success-shaped
  response.

## Current behavior and constraints

- `src/frontend/app.py` is a single Streamlit chat screen. It builds the graph
  at startup, passes the complete conversation to `graph.astream`, and renders
  custom-mode text incrementally.
- The current browser session owns message history and voice reply state. There
  is no chat HTTP API or durable conversation store.
- Voice input is transcribed from browser-recorded bytes by
  `src/backend/voice.py`, with a configured 25 MiB default size limit.
  Synthesized replies come from the optional local Qwen TTS service and are
  played once automatically; the UI has a retry action when synthesis fails.
- Voice-mode graph calls explicitly disable LangSmith tracing and callbacks;
  the API must preserve that behavior when carrying the selected mode.
- `src/backend/artifacts.py` validates the processed interview data required by
  the graph. The API must fail clearly at startup if those artifacts are
  missing.
- FastAPI is currently in the development dependency group. The TTS container
  installs FastAPI and Uvicorn independently; the new Python API image needs
  FastAPI, an ASGI server, and `python-multipart` as runtime dependencies.
  `python-multipart` is required for FastAPI to parse the browser's multipart
  audio upload.
- `Dockerfile` and the `interview-me` Compose service currently run Streamlit on
  port 8501. `compose.yaml` also defines an optional GPU `qwen-tts` service and
  mounts interview data into the app container.
- The repository has no existing Next.js project or Node package manifest.

## Approaches considered

1. **Next.js UI with a FastAPI boundary over the existing Python backend
   (selected).** Keeps the graph, retrieval, and voice implementation intact
   while giving the new UI a stable HTTP boundary. This best supports behavior
   parity and the requested replacement.
2. **Rewrite the agent and supporting backend in TypeScript.** This would
   duplicate or replace mature Python graph and retrieval behavior, increasing
   migration risk without improving the UI itself.
3. **Keep Streamlit and embed or proxy a Next.js surface around it.** This
   retains the old runtime and does not provide a clean, replaceable frontend
   boundary.

The selected approach is option 1, with the centered chat layout chosen from
the two visual mockups.

## Design

### Web application

- Add a TypeScript Next.js App Router application under `web/`.
- The main page is a single chat view: compact “Interview Me” header, centered
  conversation column, welcome text and starter prompts for an empty
  conversation, message history, and a composer anchored below the conversation.
- Use a clear Text/Voice selector. Keep typed chat available in either mode.
  Voice mode adds browser microphone recording controls and displays
  transcription errors with a dismiss/retry action.
- Stream assistant content into the conversation as it arrives. Keep the final
  assistant text if speech synthesis fails; show a useful error and a retry/play
  control rather than discarding the answer.
- In Voice mode, request synthesized audio after the text answer completes,
  autoplay it once, and provide replay controls. Respect browser autoplay
  restrictions by leaving an explicit play action available.
- Keep message and audio state in client memory for the active browser session;
  do not create accounts or a persistence layer. The theme toggle may retain
  its preference in browser storage.
- Use accessible labels, keyboard-operable controls, visible focus states, and
  responsive layouts that work well on desktop and remain usable on mobile.

### Python API

- Add `src/backend/api.py` as the FastAPI application. Initialize the graph
  once during application lifespan and validate data artifacts before serving
  requests. Expose a health endpoint for Compose readiness.
- Add a streaming chat endpoint that accepts the selected `Text`/`Voice` mode
  and ordered user/assistant messages, reconstructs the corresponding
  LangChain messages, and invokes the existing graph. Stream incremental
  content and a terminal completion/error event so the web client can render
  the answer without changing graph behavior. For Voice mode, disable tracing
  and pass an empty callback list, matching the current adapter.
- Add a transcription endpoint that accepts browser-recorded audio, calls the
  existing `transcribe_audio`, and returns the transcript. Preserve the current
  size limit and user-facing validation errors.
- Add a synthesis endpoint that calls the existing `synthesize_speech` and
  returns WAV audio. Surface synthesis errors as explicit API errors.
- Keep the API stateless with respect to conversation history: the browser
  sends the current message list with each chat request. Do not write messages
  or recordings to disk.

### Same-origin API forwarding

- The browser calls same-origin Next.js route handlers for chat streaming,
  transcription, and synthesis.
- Those route handlers forward requests to the Python API using a server-side
  `API_BASE_URL`. Preserve streaming response bodies and audio/error status
  codes. This avoids browser CORS configuration and keeps the Python API port
  internal to Docker Compose.

### Runtime and documentation

- Replace the Streamlit command in the main Docker image with the FastAPI
  server. Add a Next.js production container and update Compose to start the
  web and API services, publish the web UI on port 3000, and keep the API
  internal.
- Keep the optional `qwen-tts` profile and configure the Python API to reach it
  over the Compose network. Preserve the current interview-data mount and
  text-only operation when the voice service is stopped.
- Promote FastAPI and the ASGI server to runtime Python dependencies, remove
  Streamlit from runtime dependencies, and remove the obsolete Streamlit UI
  after parity is verified.
- Update the README with Compose startup, local development commands, voice
  prerequisites, and the new UI/API service boundaries.

## Validation

- Add focused API tests for message validation, streamed assistant output,
  Voice-mode tracing suppression, transcription and synthesis success/error
  handling, and health readiness.
- Add focused frontend checks for the chat composer, mode selection,
  incremental responses, voice errors/retry, and responsive/theme behavior
  using the project's chosen Next.js test setup.
- Run the existing Python test suite to ensure graph, retrieval, artifact, and
  voice behavior remains unchanged.
- Build and smoke-test the Docker Compose application in text mode; test the
  optional voice path where available.

## Decisions left to the builder

- Choose the smallest stable Next.js, TypeScript, and test-tool versions
  compatible with the available Node runtime.
- Choose accessible component and styling primitives without introducing a
  heavy design-system dependency.
- Define exact API event names and payload validation while preserving the
  contract described above.
- Choose the narrowest health/readiness check that verifies startup without
  unnecessarily invoking model providers.
- Include `python-multipart` as a runtime dependency for FastAPI multipart
  audio parsing; the existing pyproject does not yet include it.
