# Interview-Me Assistant

An interview assistant that delivers first-person responses grounded exclusively in approved resume and project evidence.

Key capabilities:

- Guarded routing for interview questions, greetings, and prohibited requests
- Evidence-scoped answers from approved resume fields and project records
- Hybrid project retrieval using Chroma, BM25, and reciprocal rank fusion
- Streaming responses in a responsive Next.js chat interface
- Optional browser-microphone voice input and local GPU speech output

## Quick Start

For the recommended Docker Compose run, you need Docker Compose and an
OpenRouter API key.

1. Create the environment file and configure the model-provider key and
   interviewee's GitHub username:

   ```bash
   cp .env.example .env
   ```

   ```dotenv
   OPENROUTER_API_KEY=your-api-key
   GITHUB_USERNAME=your-github-username
   ```

2. On the machine where Docker Compose will run, provide the interviewee's
   source files. `api/data/` is gitignored, so these files are not
   included in a clone or pull; copy them to the host before continuing:
   - **Resume:** `api/data/raw/resume/resume.pdf`
   - **GitHub account:** set `GITHUB_USERNAME` above to the account username,
     not a profile URL.
   - **Voice (optional):** `api/data/raw/voice/my_voice.wav` and
     `api/data/raw/voice/my_voice.txt`. Use these exact filenames to
     enable voice replies.

3. Generate the profile and project artifacts on that host:

   ```bash
   docker compose run --build --rm api \
     uv run --no-dev python -m api.ingest --regenerate-json
   ```

4. Build and start the web app and Python API:

   ```bash
   docker compose up --build
   ```

Open [http://localhost:3000](http://localhost:3000). The web app is the only
service published to the host; the Python API runs internally on port 8000.
Conversation history and voice recordings are kept only in the active browser
session. The theme preference is stored in browser storage.

### Local development

For local development, install Python 3.11 or newer, [uv](https://docs.astral.sh/uv/),
and Node.js 24 or newer:

```bash
uv sync
npm --prefix web ci
```

Start the API and Next.js development server in separate terminals:

```bash
uv run uvicorn api.api:app --reload --host 127.0.0.1 --port 8000
```

```bash
API_BASE_URL=http://127.0.0.1:8000 npm --prefix web run dev -- --hostname 127.0.0.1
```

Open [http://localhost:3000](http://localhost:3000). The Python API loads
configuration from the root `.env`; the Next.js server uses `API_BASE_URL` to
forward same-origin requests to it.

The defaults in `.env.example` configure the main, guard, embedding, and
evaluation models. `GITHUB_USERNAME` is only required when regenerating project
data. Keep `.env` local and never commit it.

## AG-UI API

The FastAPI service exposes `POST /agent` as its portable AG-UI run endpoint.
Clients provide a `threadId`, a fresh `runId` for each turn, and the complete
ordered `messages` history. The response is an SSE stream of JSON AG-UI events
in `data:` lines, including run lifecycle and assistant text events. The
Next.js app uses the official `@ag-ui/client` `HttpAgent` through its same-origin
`/api/agent` forwarder; other AG-UI frontends can connect directly to the FastAPI
service.

Voice input is supported as an inline audio data source in a user message:

```json
{
  "type": "audio",
  "source": {
    "type": "data",
    "value": "<base64-encoded audio>",
    "mimeType": "audio/webm"
  }
}
```

The API transcribes inline audio and emits a `MESSAGES_SNAPSHOT` containing the
normalized text history. It does not fetch audio URLs or provider file
references; valid but unsupported content ends the run with `RUN_ERROR` and
code `UNSUPPORTED_INPUT`. `/voice/synthesize` remains an optional,
application-specific helper for clients that want speech output; it is not
part of the AG-UI contract.

## Voice Chat (Optional)

Voice mode adds browser microphone transcription and synthesized replies. Text
chat works without the optional TTS service or a GPU. Microphone input is
transcribed by faster-whisper on the CPU; replies use SGLang-Omni with the
Qwen3-TTS Base model on an NVIDIA GPU. To enable voice, provide the reference
audio and its transcript at `api/data/raw/voice/my_voice.wav` and
`api/data/raw/voice/my_voice.txt`, and install a compatible NVIDIA driver and
NVIDIA Container Toolkit. Start the complete Compose stack with:

```bash
docker compose -f compose.yaml -f compose.voice.yaml --profile voice up --build
```

The first start downloads the TTS model into a persistent Docker volume. Wait
until `qwen-tts` is healthy, then select **Voice**. The `voice` profile is not
started by the default Compose command. Voice output sends the local reference
audio and transcript to SGLang-Omni for cloning. At startup, the service
downmixes and resamples a temporary copy of the reference audio to fit the
service's upload limit; the original file is left unchanged. There is no
fallback to a different TTS service if it is unavailable.

Speech transcription and synthesis run locally; the conversation is sent to
your configured chat-model provider to generate replies.

To trace graph, agent, tool, and model runs in LangSmith, set
`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in `.env`.

The graph entry point is `api.graph:graph`.

## Agent Architecture

The LangGraph workflow has three nodes. `guard_route` is a conditional router
that selects one node based on the conversation.

```mermaid
flowchart TD
  Start([START]) --> Guard{guard_route}
  Guard -->|safe| Main[main_agent]
  Guard -->|greeting| Greeting[greeting]
  Guard -->|prohibited| Refusal[refuse_to_answer]
  Main -.->|field lookup| Resume[Resume field tools]
  Main -.->|project query| Project[get_project_detail]
  Resume -.->|profile evidence| Main
  Project -.->|ranked project evidence| Main
  Main --> End([END])
  Greeting --> End
  Refusal --> End
```

Solid arrows are LangGraph transitions. Dashed arrows show internal tool routing
within `main_agent`; the tools are not additional graph nodes.

| Graph element        | Type               | Purpose                                                                                                                                                   |
| -------------------- | ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `guard_route`        | Conditional router | Classifies the conversation as safe, greeting, or prohibited.                                                                                             |
| `main_agent`         | LangGraph node     | Routes questions to the appropriate tool and streams a grounded first-person answer.                                                                      |
| Resume field tools   | Tool               | Return approved profile evidence as Markdown with source labels for general interview questions.                                                          |
| `get_project_detail` | Tool               | Runs hybrid Chroma and BM25 search, then formats ranked Chroma documents as Markdown with source and section labels; a project may appear more than once. |
| `greeting`           | LangGraph node     | Returns a deterministic greeting without invoking the main agent.                                                                                         |
| `refuse_to_answer`   | LangGraph node     | Returns a deterministic response when the guard rejects a request.                                                                                        |

## Workflow Diagrams

The editable SVG diagrams in the repository root document agent routing,
[voice mode](./voice-mode-workflow.svg), resume ingestion and retrieval, and
GitHub project ingestion and search. Ask Copilot to diagram a specific function
or workflow (for example, "show the project ingestion and retrieval flow") with
the [project-workflow-diagrams skill](.github/skills/project-workflow-diagrams/SKILL.md).
It traces the implementation and creates a new, source-grounded SVG without
overwriting the existing reference diagrams.

## Data Layout and Rebuilding Indexes

The ingestion pipeline keeps source inputs and snapshots in
`api/data/raw` and writes the generated profile and retrieval indexes
to `api/data/processed`.
Project retrieval reads passages and metadata from Chroma; the saved
`raw/projects/projects.json` snapshot is used during indexing, not for
question-time lookups.

```text
api/data/
├── raw/
│   ├── resume/resume.pdf
│   ├── projects/projects.json
│   └── voice/
│       ├── my_voice.wav
│       └── my_voice.txt
└── processed/
    ├── profile.json
    └── projects/
        ├── chroma/
        └── projects.bm25.pkl
```

For local development, rebuild indexes from the saved project snapshot without
refreshing source records with `uv run python -m api.ingest`. Add
`--regenerate-json` when you also want to refresh the profile and GitHub project
snapshot.

## Project Layout

| Path                  | Purpose                                                                |
| --------------------- | ---------------------------------------------------------------------- |
| `api/`                | Python API, workflow orchestration, ingestion, and evidence retrieval. |
| `api/graph`           | Request routing, main agent, evidence tools, and hybrid retrieval.     |
| `api/ingest`          | Resume extraction and GitHub project indexing pipelines.               |
| `api/data/raw`        | Resume, voice references, and saved GitHub project snapshot.           |
| `api/data/processed`  | Generated profile and persisted Chroma/BM25 search indexes.            |
| `web/`                | Next.js chat interface and same-origin API forwarders.                 |
| `api/api.py`          | FastAPI AG-UI run endpoint and optional speech-synthesis helper.        |
| `api/voice.py`        | Local microphone-transcription and SGLang-Omni TTS client adapters.    |
| `Dockerfile.tts`      | Optional GPU SGLang-Omni Qwen3-TTS service image.                      |
| `qwen3-tts-omni.yaml` | SGLang-Omni Qwen3-TTS model configuration.                             |
| `tests`               | Deterministic unit and integration tests.                              |
| `eval`                | Golden cases, DeepEval runner, cached results, and reports.            |

## Run the Tests

Run the complete pytest suite from the repository root:

```bash
uv run pytest
```

These tests cover graph routing, artifact cleanup, ingestion, project indexing,
and hybrid project retrieval. The DeepEval workflow below is separate and makes
live model requests.

## Run the Evaluation

The DeepEval suite runs 27 golden interview cases against the graph. The 24
answerable cases are scored for hallucination, answer relevancy, faithfulness,
contextual precision, and contextual recall. The 3 cases tagged
`should_abstain` are scored only with the `Correct Abstention` G-Eval metric.
Metrics must meet their configured thresholds (default `0.5`). This command
makes live model requests and may incur provider costs.

```bash
uv run eval/eval_agent.py
```

By default, the evaluator reuses `eval/interview_agent_test_cases.jsonl` when
the cache is present and valid. Regenerate the agent responses and overwrite
that cache with:

```bash
uv run eval/eval_agent.py --rerun
```

### Latest evaluation results

Run on 2026-10-20, with answerable and abstention cases evaluated separately:

| Case group |  Cases | Passed | Failed |  Pass rate |
| ---------- | -----: | -----: | -----: | ---------: |
| Answerable |     24 |     22 |      2 |     91.67% |
| Abstention |      3 |      3 |      0 |    100.00% |
| **Total**  | **27** | **25** |  **2** | **92.59%** |

| Group      | Metric                      | Average score | Metric pass rate |
| ---------- | --------------------------- | ------------: | ---------------: |
| Answerable | Hallucination               |          1.00 |          24 / 24 |
| Answerable | Answer relevancy            |          0.99 |          24 / 24 |
| Answerable | Faithfulness                |          0.99 |          24 / 24 |
| Answerable | Contextual precision        |          0.85 |          22 / 24 |
| Answerable | Contextual recall           |          0.90 |          24 / 24 |
| Abstention | Correct Abstention (G-Eval) |          1.00 |            3 / 3 |

Per-case reports: [answerable cases](eval/eval_reports/answerable/evaluation_20261020_004128.md) · [abstention cases](eval/eval_reports/abstention/evaluation_20261020_004133.md).

### Findings

- **Overall success is steady:** 25 of 27 cases passed (92.59%), matching the
  previous run. All 3 unsupported-claim and prompt-injection cases passed
  `Correct Abstention` with an average score of 1.00.
- **Grounding remains strong:** all 24 answerable cases passed hallucination,
  answer relevancy, faithfulness, and contextual recall. Their average scores
  were 1.00, 0.99, 0.99, and 0.90, respectively.
- **Contextual precision remains the main weakness:** its average rose slightly
  from 0.84 to 0.85, with 22 of 24 cases passing. `video-slide-report` scored
  0.47 and `healthcare-vague-intent` scored 0.38, both below the 0.50
  threshold. In each, the answer included more detail than the concise expected
  response; the healthcare answer also expanded into a second project. This
  points to answer focus and retrieval precision as the next areas to improve,
  rather than a broad grounding or abstention failure.

### Future work

1. Add model latency, token usage, estimated cost, and retrieval diagnostics to
   LangSmith traces and an optional local debug view.
2. Harden deployment with authentication, rate limiting, request timeouts, and
   user-friendly recovery when model or retrieval providers are unavailable.
3. Expand evaluation with multi-turn and guard-route cases, format compliance,
   and multilingual prompts.

## Support

If you find this work useful, please ⭐ [star the repository on GitHub](https://github.com/wcfbrian/Interview-Me-Assistant.git).
