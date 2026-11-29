# Interview-Me Assistant

A LangGraph-powered interview assistant that delivers first-person responses grounded exclusively in approved resume and project evidence.

Key capabilities:

- Guarded routing for interview questions, greetings, and prohibited requests
- Evidence-scoped answers from approved resume fields and project records
- Hybrid project retrieval using Chroma, BM25, and reciprocal rank fusion
- Streaming responses in a conversational Streamlit interface
- Optional browser-microphone voice input and local GPU speech output

## Quick Start

For a local run, you need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/),
and an OpenRouter API key.

1. Install dependencies and create the environment file:

```bash
cp .env.example .env
uv sync
```

2. Add your API key to `.env`:

```dotenv
OPENROUTER_API_KEY=your-api-key
```

3. Start the application in text mode:

```bash
uv run streamlit run src/frontend/app.py --server.maxUploadSize=26
```

Open [http://localhost:8501](http://localhost:8501), enter an interview
question, and watch the grounded response stream into the chat. Conversation
history is retained for follow-up questions during the browser session.

To enable Voice mode in the local `uv` app, place your WAV recording and
transcript at `src/backend/data/raw/voice/my_voice.wav` and
`src/backend/data/raw/voice/my_voice.txt`. With an NVIDIA GPU, compatible
driver, and NVIDIA Container Toolkit, start the voice service in another
terminal:

```bash
docker compose --profile voice up --build qwen-tts
```

Wait for the service to become healthy, then select **Voice** in the app.
Docker Compose runs only the GPU voice service; the app remains running with
`uv`.

Alternatively, run the application with Docker:

```bash
docker compose up --build
```

The container exposes the same interface at
[http://localhost:8501](http://localhost:8501).

The defaults in `.env.example` configure the main, guard, embedding, and
evaluation models. `GITHUB_USERNAME` is only required when regenerating project
data. Keep `.env` local and never commit it.

## Voice Chat (Optional)

Voice mode lets you talk to the assistant and hear replies in a cloned voice.
The app starts in Text mode; use the **Text / Voice** switch to choose a mode.
For an all-Docker setup, use the same voice files and GPU prerequisites above,
then start the app with the voice service:

```bash
docker compose --profile voice up --build
```

Wait until the `qwen-tts` service is healthy before selecting **Voice**. The
model and prepared voice are cached in Docker volumes. Text mode works without
a GPU or the voice service.

Speech transcription and synthesis run locally; the conversation is sent to
your configured chat-model provider to generate replies.

To trace graph, agent, tool, and model runs in LangSmith, set
`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in `.env`.

The graph entry point is `src.backend.graph:graph`.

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
  Main -.->|project query| Project[  RAG subagent \n get_project_detail]
  Resume -.->|profile evidence| Main
  Project -.->|ranked project evidence| Main
  Main --> End([END])
  Greeting --> End
  Refusal --> End
```

Solid arrows are LangGraph transitions. Dashed arrows show internal tool routing
within `main_agent`; the tools are not additional graph nodes.

| Graph element              | Type               | Purpose                                                                              |
| -------------------------- | ------------------ | ------------------------------------------------------------------------------------ |
| `guard_route`              | Conditional router | Classifies the conversation as safe, greeting, or prohibited.                        |
| `main_agent`               | LangGraph node     | Routes questions to the appropriate tool and streams a grounded first-person answer. |
| Resume field tools         | Tool               | Return approved profile evidence as Markdown with source labels for general interview questions. |
| `get_project_detail`       | Tool               | Runs hybrid Chroma and BM25 search, then formats ranked Chroma documents as Markdown with source and section labels; a project may appear more than once. |
| `greeting`                 | LangGraph node     | Returns a deterministic greeting without invoking the main agent.                    |
| `refuse_to_answer` | LangGraph node     | Returns a deterministic response when the guard rejects a request.                   |

## Workflow Diagrams

The editable SVG diagrams in the repository root document agent routing,
[voice mode](./voice-mode-workflow.svg), resume ingestion and retrieval, and
GitHub project ingestion and search. Ask Copilot to diagram a specific function
or workflow (for example, "show the project ingestion and retrieval flow") with
the [project-workflow-diagrams skill](.github/skills/project-workflow-diagrams/SKILL.md).
It traces the implementation and creates a new, source-grounded SVG without
overwriting the existing reference diagrams.

## Initialize Data

The app requires a generated profile, project list, and retrieval index. Put
your resume at `src/backend/data/raw/resume/resume.pdf`, set
`GITHUB_USERNAME`, and run the ingestion pipeline:

```bash
uv run python -m src.backend.ingest --regenerate-json
```

This keeps source inputs and snapshots in `src/backend/data/raw` and writes the
generated profile and retrieval indexes to `src/backend/data/processed`.
Project retrieval reads passages and metadata from Chroma; the saved
`raw/projects/projects.json` snapshot is used during indexing, not for
question-time lookups.

```text
src/backend/data/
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

To rebuild indexes from the saved project snapshot without refreshing source
records, run `uv run python -m src.backend.ingest`. Use `--regenerate-json` when
you also want to refresh the profile and GitHub project snapshot.

## Project Layout

| Path                          | Purpose                                                            |
| ----------------------------- | ------------------------------------------------------------------ |
| `src/backend/graph`           | Request routing, main agent, evidence tools, and hybrid retrieval. |
| `src/backend/ingest`          | Resume extraction and GitHub project indexing pipelines.           |
| `src/backend/data/raw`        | Resume, voice references, and saved GitHub project snapshot.       |
| `src/backend/data/processed`  | Generated profile and persisted Chroma/BM25 search indexes.        |
| `src/frontend/app.py`         | Streamlit chat interface and response streaming adapter.           |
| `src/backend/voice.py`        | Local microphone-transcription and TTS client adapters.            |
| `src/backend/tts_service.py`  | Isolated GPU Qwen3-TTS service.                                    |
| `tests`                       | Deterministic unit and integration tests.                          |
| `eval`                        | Golden cases, DeepEval runner, cached results, and reports.        |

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

| Case group | Cases | Passed | Failed | Pass rate |
| ---------- | ----: | -----: | -----: | --------: |
| Answerable | 24    | 22     | 2      | 91.67%   |
| Abstention | 3     | 3      | 0      | 100.00%  |
| **Total**  | **27**| **25** | **2**  | **92.59%** |

| Group      | Metric                      | Average score | Metric pass rate |
| ---------- | --------------------------- | ------------: | ---------------: |
| Answerable | Hallucination               | 1.00          | 24 / 24          |
| Answerable | Answer relevancy             | 0.99          | 24 / 24          |
| Answerable | Faithfulness                 | 0.99          | 24 / 24          |
| Answerable | Contextual precision         | 0.85          | 22 / 24          |
| Answerable | Contextual recall            | 0.90          | 24 / 24          |
| Abstention | Correct Abstention (G-Eval) | 1.00          | 3 / 3            |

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
