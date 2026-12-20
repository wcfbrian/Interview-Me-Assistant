import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import ChatExperience from "./ChatExperience";

const THREAD_ID = "thread-1";
const RUN_ID = "run-1";
const MESSAGE_ID = "assistant-1";

type TestEvent = Record<string, unknown>;

function encodeEvent(event: TestEvent) {
  return `data: ${JSON.stringify(event)}\n\n`;
}

function sseResponse(events: TestEvent[]) {
  return new Response(
    events.map(encodeEvent).join(""),
    { headers: { "Content-Type": "text/event-stream" } },
  );
}

function completedResponse(content: string) {
  return sseResponse([
    { type: "RUN_STARTED", threadId: THREAD_ID, runId: RUN_ID },
    {
      type: "TEXT_MESSAGE_START",
      messageId: MESSAGE_ID,
      role: "assistant",
    },
    {
      type: "TEXT_MESSAGE_CONTENT",
      messageId: MESSAGE_ID,
      delta: content,
    },
    { type: "TEXT_MESSAGE_END", messageId: MESSAGE_ID },
    { type: "RUN_FINISHED", threadId: THREAD_ID, runId: RUN_ID },
  ]);
}

function textStreamStart(delta: string) {
  return [
    { type: "RUN_STARTED", threadId: THREAD_ID, runId: RUN_ID },
    {
      type: "TEXT_MESSAGE_START",
      messageId: MESSAGE_ID,
      role: "assistant",
    },
    {
      type: "TEXT_MESSAGE_CONTENT",
      messageId: MESSAGE_ID,
      delta,
    },
  ];
}

class MockMediaRecorder {
  static instance: MockMediaRecorder | undefined;
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  state: "inactive" | "recording" = "inactive";
  mimeType = "audio/webm";

  constructor(readonly stream: MediaStream) {
    MockMediaRecorder.instance = this;
  }

  start() {
    this.state = "recording";
  }

  stop() {
    this.state = "inactive";
    this.ondataavailable?.({
      data: new Blob(["voice bytes"], { type: this.mimeType }),
    });
    this.onstop?.();
  }
}

function sendMessage(content: string) {
  fireEvent.change(screen.getByRole("textbox", { name: "Message your interviewer" }), {
    target: { value: content },
  });
  fireEvent.click(screen.getByRole("button", { name: "Send message" }));
}

describe("ChatExperience", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    localStorage.clear();
    vi.stubGlobal("fetch", fetchMock);
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: vi.fn().mockResolvedValue(undefined),
    });
    Object.defineProperty(HTMLMediaElement.prototype, "pause", {
      configurable: true,
      value: vi.fn(),
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test("welcomes interviewers and offers starter prompts", () => {
    render(<ChatExperience />);

    expect(
      screen.getByRole("heading", { name: "You're the interviewer." }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Hi, what is your name?" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tell me your story." })).toBeInTheDocument();
    expect(
      screen.getByText(/I'm your AI candidate/i),
    ).toBeInTheDocument();
  });

  test("restarts a voice conversation and clears draft and audio while preserving mode and theme", async () => {
    const revokeObjectURL = vi.fn();
    const pause = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:voice-reply"),
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      value: revokeObjectURL,
    });
    Object.defineProperty(HTMLMediaElement.prototype, "pause", {
      configurable: true,
      value: pause,
    });
    fetchMock
      .mockResolvedValueOnce(completedResponse("A spoken answer."))
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );
    localStorage.setItem("theme", "dark");

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Please speak your answer");
    expect(
      await screen.findByRole("button", { name: "Replay voice reply" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("textbox", { name: "Message your interviewer" }),
    ).toBeInTheDocument();

    fireEvent.change(
      screen.getByRole("textbox", { name: "Message your interviewer" }),
      { target: { value: "Unsent draft" } },
    );
    fireEvent.click(screen.getByRole("button", { name: "Restart interview" }));

    expect(
      screen.getByRole("heading", { name: "You're the interviewer." }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("log", { name: "Conversation" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Replay voice reply" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Voice reply audio")).not.toBeInTheDocument();
    expect(
      screen.getByRole("textbox", { name: "Message your interviewer" }),
    ).toHaveValue("");
    expect(screen.getByRole("button", { name: "Voice" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(document.querySelector(".app-shell")).toHaveAttribute(
      "data-theme",
      "dark",
    );
    expect(pause).toHaveBeenCalledOnce();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:voice-reply");
  });

  test("disables the top-left restart control while a response is in progress", async () => {
    let resolveResponse!: (response: Response) => void;
    fetchMock.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveResponse = resolve;
      }),
    );

    render(<ChatExperience />);
    sendMessage("Start an interview");

    const restartButton = await screen.findByRole("button", {
      name: "Restart interview",
    });
    expect(restartButton).toHaveClass("brand");
    expect(restartButton).toBeDisabled();
    expect(screen.queryByText("Restart interview")).not.toBeInTheDocument();

    resolveResponse(completedResponse("Response complete."));
    expect(await screen.findByText("Response complete.")).toBeInTheDocument();
  });

  test("streams assistant tokens into the visible conversation", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        new ReadableStream({
          start(controller) {
            for (const event of textStreamStart("A strong start")) {
              controller.enqueue(
                new TextEncoder().encode(encodeEvent(event)),
              );
            }
            setTimeout(() => {
              controller.enqueue(
                new TextEncoder().encode(
                  encodeEvent({
                    type: "TEXT_MESSAGE_CONTENT",
                    messageId: MESSAGE_ID,
                    delta: " to your answer.",
                  }) +
                    encodeEvent({
                      type: "TEXT_MESSAGE_END",
                      messageId: MESSAGE_ID,
                    }) +
                    encodeEvent({
                      type: "RUN_FINISHED",
                      threadId: THREAD_ID,
                      runId: RUN_ID,
                    }),
                ),
              );
              controller.close();
            }, 10);
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      ),
    );

    render(<ChatExperience />);
    sendMessage("Help me prepare");

    expect(await screen.findByText("A strong start")).toBeInTheDocument();
    expect(
      await screen.findByText("A strong start to your answer."),
    ).toBeInTheDocument();
  });

  test("displays completion content when the response has no tokens", async () => {
    fetchMock.mockResolvedValueOnce(
      completedResponse("Welcome, and good luck."),
    );

    render(<ChatExperience />);
    sendMessage("Hello");

    expect(await screen.findByText("Welcome, and good luck.")).toBeInTheDocument();
  });

  test.each([
    ["RUN_ERROR", "run error"],
    ["Network unavailable.", "transport error"],
    ["The assistant returned an incomplete response.", "truncated stream"],
    ["Gateway unavailable.", "HTTP failure"],
  ])("excludes failed assistant output after a %s", async (message, failure) => {
    if (failure === "run error") {
      fetchMock.mockResolvedValueOnce(
        sseResponse([
          { type: "RUN_STARTED", threadId: THREAD_ID, runId: RUN_ID },
          { type: "RUN_ERROR", message, code: "AGENT_FAILURE" },
        ]),
      );
    } else if (failure === "truncated stream") {
      fetchMock.mockResolvedValueOnce(
        sseResponse([
          { type: "RUN_STARTED", threadId: THREAD_ID, runId: RUN_ID },
          {
            type: "TEXT_MESSAGE_START",
            messageId: MESSAGE_ID,
            role: "assistant",
          },
          {
            type: "TEXT_MESSAGE_CONTENT",
            messageId: MESSAGE_ID,
            delta: "Partial response.",
          },
          { type: "TEXT_MESSAGE_END", messageId: MESSAGE_ID },
        ]),
      );
    } else if (failure === "HTTP failure") {
      fetchMock.mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: message }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      );
    } else {
      fetchMock.mockRejectedValueOnce(new Error(message));
    }
    fetchMock.mockResolvedValueOnce(completedResponse("Recovered answer."));

    render(<ChatExperience />);
    sendMessage("First question");
    expect(await screen.findByText(message)).toBeInTheDocument();
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Restart interview" }),
      ).toBeEnabled();
    });

    sendMessage("Second question");
    expect(await screen.findByText("Recovered answer.")).toBeInTheDocument();

    const request = JSON.parse(String(fetchMock.mock.calls[1][1]?.body));
    expect(request.messages).toMatchObject([
      { role: "user", content: "First question" },
      { role: "user", content: "Second question" },
    ]);
  });

  test("sends the complete ordered conversation on each turn", async () => {
    fetchMock
      .mockResolvedValueOnce(completedResponse("First answer"))
      .mockResolvedValueOnce(completedResponse("Second answer"))
      .mockResolvedValueOnce(completedResponse("Third answer"));

    render(<ChatExperience />);
    sendMessage("First question");
    expect(await screen.findByText("First answer")).toBeInTheDocument();

    const composer = screen.getByRole("textbox", {
      name: "Message your interviewer",
    });
    fireEvent.change(composer, { target: { value: "Follow-up question" } });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled();
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Second answer")).toBeInTheDocument();

    const firstRequest = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    const secondRequest = JSON.parse(String(fetchMock.mock.calls[1][1]?.body));
    expect(new Headers(fetchMock.mock.calls[0][1]?.headers).get("accept")).toBe(
      "text/event-stream",
    );
    expect(secondRequest).toMatchObject({
      threadId: expect.any(String),
      runId: expect.any(String),
      forwardedProps: { mode: "Text" },
      messages: [
        { id: expect.any(String), role: "user", content: "First question" },
        { id: expect.any(String), role: "assistant", content: "First answer" },
        { id: expect.any(String), role: "user", content: "Follow-up question" },
      ],
    });
    expect(secondRequest.threadId).toBe(firstRequest.threadId);
    expect(secondRequest.runId).not.toBe(firstRequest.runId);
    expect(secondRequest.mode).toBeUndefined();

    fireEvent.click(screen.getByRole("button", { name: "Restart interview" }));
    sendMessage("Start a new interview");
    expect(await screen.findByText("Third answer")).toBeInTheDocument();

    const thirdRequest = JSON.parse(String(fetchMock.mock.calls[2][1]?.body));
    expect(thirdRequest.threadId).not.toBe(firstRequest.threadId);
  });

  test("keeps typed chat available when Voice mode is selected", async () => {
    fetchMock
      .mockResolvedValueOnce(completedResponse("Text answer"))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "TTS is offline" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Can I still type?");

    expect(await screen.findByText("Text answer")).toBeInTheDocument();
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toMatchObject({
      forwardedProps: { mode: "Voice" },
      messages: [{ role: "user", content: "Can I still type?" }],
    });
  });

  test("submits voice as AG-UI audio and displays the normalized transcript", async () => {
    vi.stubGlobal("MediaRecorder", MockMediaRecorder);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getTracks: () => [{ stop: vi.fn() }],
        }),
      },
    });
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:voice-reply"),
    });
    fetchMock
      .mockResolvedValueOnce(
        sseResponse([
          { type: "RUN_STARTED", threadId: THREAD_ID, runId: RUN_ID },
          {
            type: "MESSAGES_SNAPSHOT",
            messages: [
              { id: "user-1", role: "user", content: "My spoken question." },
            ],
          },
          {
            type: "TEXT_MESSAGE_START",
            messageId: MESSAGE_ID,
            role: "assistant",
          },
          {
            type: "TEXT_MESSAGE_CONTENT",
            messageId: MESSAGE_ID,
            delta: "A spoken answer.",
          },
          { type: "TEXT_MESSAGE_END", messageId: MESSAGE_ID },
          { type: "RUN_FINISHED", threadId: THREAD_ID, runId: RUN_ID },
        ]),
      )
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    fireEvent.click(screen.getByRole("button", { name: "Start voice recording" }));
    await screen.findByRole("button", { name: "Stop recording" });
    fireEvent.click(screen.getByRole("button", { name: "Stop recording" }));

    expect(await screen.findByText("My spoken question.")).toBeInTheDocument();
    const request = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(request).toMatchObject({
      threadId: expect.any(String),
      runId: expect.any(String),
      forwardedProps: { mode: "Voice" },
      messages: [
        {
          id: expect.any(String),
          role: "user",
          content: [
            {
              type: "audio",
              source: {
                type: "data",
                value: "dm9pY2UgYnl0ZXM=",
                mimeType: "audio/webm",
              },
            },
          ],
        },
      ],
    });
    expect(request.mode).toBeUndefined();
  });

  test("starts TTS during chat and pauses sentence consumption at the three-segment limit", async () => {
    let streamController!: ReadableStreamDefaultController<Uint8Array>;
    const streamResponse = new Response(
      new ReadableStream({
        start(controller) {
          streamController = controller;
          controller.enqueue(
            new TextEncoder().encode(
              textStreamStart(
                "First sentence. Second sentence. Third sentence. Fourth sentence. ",
              )
                .map(encodeEvent)
                .join(""),
            ),
          );
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
    const pendingTtsResponses: Array<(response: Response) => void> = [];
    const playedSources: string[] = [];
    let audioUrl = 0;
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn(() => `blob:voice-${++audioUrl}`),
    });
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: vi.fn(function (this: HTMLMediaElement) {
        playedSources.push(this.getAttribute("src") ?? "");
        return Promise.resolve();
      }),
    });
    fetchMock
      .mockResolvedValueOnce(streamResponse)
      .mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            pendingTtsResponses.push(resolve);
          }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Speak while you answer");

    await waitFor(() => expect(pendingTtsResponses).toHaveLength(1));
    const resolveTts = async (index: number, waitForNext = true) => {
      pendingTtsResponses[index](
        new Response(new Blob([`wav-${index}`]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );
      if (waitForNext) {
        await waitFor(() =>
          expect(pendingTtsResponses.length).toBeGreaterThan(index + 1),
        );
      }
    };

    await resolveTts(0);
    const pauseButton = await screen.findByRole("button", {
      name: "Pause voice reply",
    });
    const replayButton = screen.getByRole("button", {
      name: "Replay voice reply",
    });
    expect(replayButton.querySelector("svg")).toBeInTheDocument();

    fireEvent.click(pauseButton);
    expect(
      await screen.findByRole("button", { name: "Play voice reply" }),
    ).toBeInTheDocument();
    expect(replayButton).toBeInTheDocument();

    await resolveTts(1);
    expect(playedSources).toEqual(["blob:voice-1"]);
    fireEvent.click(screen.getByRole("button", { name: "Play voice reply" }));

    await resolveTts(2, false);
    await waitFor(() => expect(audioUrl).toBe(3));
    expect(pendingTtsResponses).toHaveLength(3);
    expect(playedSources).toEqual(["blob:voice-1", "blob:voice-1"]);
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).toEqual({
      text: "First sentence.",
    });
    expect(JSON.parse(String(fetchMock.mock.calls[2][1]?.body))).toEqual({
      text: "Second sentence.",
    });
    expect(JSON.parse(String(fetchMock.mock.calls[3][1]?.body))).toEqual({
      text: "Third sentence.",
    });

    fireEvent.ended(await screen.findByLabelText("Voice reply audio"));
    await waitFor(() => expect(pendingTtsResponses).toHaveLength(4));
    expect(JSON.parse(String(fetchMock.mock.calls[4][1]?.body))).toEqual({
      text: "Fourth sentence.",
    });

    pendingTtsResponses[3](
      new Response(new Blob(["wav-3"]), {
        headers: { "Content-Type": "audio/wav" },
      }),
    );
    streamController.enqueue(
      new TextEncoder().encode(
        encodeEvent({ type: "TEXT_MESSAGE_END", messageId: MESSAGE_ID }) +
          encodeEvent({
            type: "RUN_FINISHED",
            threadId: THREAD_ID,
            runId: RUN_ID,
          }),
      ),
    );
    streamController.close();
    expect(
      await screen.findByRole("button", { name: "Replay voice reply" }),
    ).toBeInTheDocument();
  });

  test("renders later SSE tokens while voice capacity is full", async () => {
    let streamController!: ReadableStreamDefaultController<Uint8Array>;
    const streamResponse = new Response(
      new ReadableStream({
        start(controller) {
          streamController = controller;
          controller.enqueue(
            new TextEncoder().encode(
              textStreamStart(
                "First sentence. Second sentence. Third sentence. ",
              )
                .map(encodeEvent)
                .join(""),
            ),
          );
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
    const pendingTtsResponses: Array<(response: Response) => void> = [];
    fetchMock
      .mockResolvedValueOnce(streamResponse)
      .mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            pendingTtsResponses.push(resolve);
          }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Speak while you answer");

    await waitFor(() => expect(pendingTtsResponses).toHaveLength(1));
    await act(async () => {
      streamController.enqueue(
        new TextEncoder().encode(
          [
            {
              type: "TEXT_MESSAGE_CONTENT",
              messageId: MESSAGE_ID,
              delta: "Fourth sentence. ",
            },
            {
              type: "TEXT_MESSAGE_CONTENT",
              messageId: MESSAGE_ID,
              delta: "Fifth sentence. ",
            },
          ]
            .map(encodeEvent)
            .join(""),
        ),
      );
    });

    expect(
      await screen.findByText(
        "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence.",
      ),
    ).toBeInTheDocument();
    expect(pendingTtsResponses).toHaveLength(1);
    await act(async () => {
      streamController.enqueue(
        new TextEncoder().encode(
          encodeEvent({
            type: "TEXT_MESSAGE_END",
            messageId: MESSAGE_ID,
          }) +
            encodeEvent({
              type: "RUN_FINISHED",
              threadId: THREAD_ID,
              runId: RUN_ID,
            }),
        ),
      );
      streamController.close();
    });
  });

  test("synthesizes the final unpunctuated text after the chat stream closes", async () => {
    let streamController!: ReadableStreamDefaultController<Uint8Array>;
    const streamResponse = new Response(
      new ReadableStream({
        start(controller) {
          streamController = controller;
          controller.enqueue(
            new TextEncoder().encode(
              textStreamStart("First sentence. Final thought")
                .map(encodeEvent)
                .join(""),
            ),
          );
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
    const ttsRequests: Array<(response: Response) => void> = [];
    fetchMock
      .mockResolvedValueOnce(streamResponse)
      .mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            ttsRequests.push(resolve);
          }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Speak the full answer");

    await waitFor(() => expect(ttsRequests).toHaveLength(1));
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).toEqual({
      text: "First sentence.",
    });
    ttsRequests[0](
      new Response(new Blob(["wav-1"]), {
        headers: { "Content-Type": "audio/wav" },
      }),
    );
    streamController.enqueue(
      new TextEncoder().encode(
        encodeEvent({ type: "TEXT_MESSAGE_END", messageId: MESSAGE_ID }) +
          encodeEvent({
            type: "RUN_FINISHED",
            threadId: THREAD_ID,
            runId: RUN_ID,
          }),
      ),
    );
    streamController.close();

    await waitFor(() => expect(ttsRequests).toHaveLength(2));
    expect(JSON.parse(String(fetchMock.mock.calls[2][1]?.body))).toEqual({
      text: "Final thought",
    });
    ttsRequests[1](
      new Response(new Blob(["wav-2"]), {
        headers: { "Content-Type": "audio/wav" },
      }),
    );
    expect(
      await screen.findByRole("button", { name: "Replay voice reply" }),
    ).toBeInTheDocument();
  });

  test("cancels pending voice synthesis when a new turn starts", async () => {
    let firstVoiceSignal: AbortSignal | null | undefined;
    const play = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: play,
    });
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:second-turn"),
    });
    fetchMock
      .mockResolvedValueOnce(completedResponse("First answer."))
      .mockImplementationOnce(
        (...args) =>
          new Promise<Response>((_resolve, reject) => {
            firstVoiceSignal = args[1]?.signal;
            firstVoiceSignal?.addEventListener(
              "abort",
              () => reject(new DOMException("Aborted", "AbortError")),
              { once: true },
            );
          }),
      )
      .mockResolvedValueOnce(
        completedResponse("Second answer."),
      )
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("First question");
    await waitFor(() => expect(firstVoiceSignal).toBeDefined());
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Restart interview" })).toBeEnabled(),
    );

    sendMessage("Second question");

    await waitFor(() => expect(play).toHaveBeenCalledOnce());
    expect(firstVoiceSignal?.aborted).toBe(true);
    expect(await screen.findByText("Second answer.")).toBeInTheDocument();
  });

  test("aborts pending voice synthesis when unmounted", async () => {
    let voiceSignal: AbortSignal | null | undefined;
    fetchMock
      .mockResolvedValueOnce(completedResponse("A spoken answer."))
      .mockImplementationOnce(
        (...args) =>
          new Promise<Response>((_resolve, reject) => {
            voiceSignal = args[1]?.signal;
            voiceSignal?.addEventListener(
              "abort",
              () => reject(new DOMException("Aborted", "AbortError")),
              { once: true },
            );
          }),
      );

    const { unmount } = render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Please speak");
    await waitFor(() => expect(voiceSignal).toBeDefined());
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Restart interview" })).toBeEnabled(),
    );

    unmount();

    expect(voiceSignal?.aborted).toBe(true);
  });

  test("keeps the text answer and offers retry when voice synthesis fails", async () => {
    fetchMock
      .mockResolvedValueOnce(completedResponse("Your answer is ready."))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "TTS is offline" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Tell me about a challenge");

    expect(await screen.findByText("Your answer is ready.")).toBeInTheDocument();
    fireEvent.click(
      await screen.findByRole("button", { name: "Retry voice reply" }),
    );

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Replay voice reply" }),
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Your answer is ready.")).toBeInTheDocument();
  });

  test("autoplays a synthesized reply once and exposes replay", async () => {
    const play = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: play,
    });
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:voice-reply"),
    });
    fetchMock
      .mockResolvedValueOnce(completedResponse("A spoken answer."))
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Please speak your answer");

    await waitFor(() => expect(play).toHaveBeenCalledTimes(1));
    expect(
      screen.getByRole("button", { name: "Replay voice reply" }),
    ).toBeInTheDocument();
  });

  test("pauses and resumes in place and replays from the beginning", async () => {
    const play = vi.fn().mockResolvedValue(undefined);
    const pause = vi.fn();
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: play,
    });
    Object.defineProperty(HTMLMediaElement.prototype, "pause", {
      configurable: true,
      value: pause,
    });
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:voice-reply"),
    });
    fetchMock
      .mockResolvedValueOnce(completedResponse("A spoken answer."))
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Please speak your answer");

    const pauseButton = await screen.findByRole("button", {
      name: "Pause voice reply",
    });
    const audio = screen.getByLabelText<HTMLAudioElement>("Voice reply audio");
    audio.currentTime = 12;

    fireEvent.click(pauseButton);
    expect(pause).toHaveBeenCalled();
    expect(audio.currentTime).toBe(12);

    fireEvent.click(screen.getByRole("button", { name: "Play voice reply" }));
    expect(play).toHaveBeenCalledTimes(2);
    expect(audio.currentTime).toBe(12);

    fireEvent.click(screen.getByRole("button", { name: "Replay voice reply" }));
    expect(play).toHaveBeenCalledTimes(3);
    expect(audio.currentTime).toBe(0);
  });

  test("offers play after autoplay is blocked", async () => {
    const play = vi
      .fn()
      .mockRejectedValueOnce(new Error("Autoplay blocked"))
      .mockResolvedValue(undefined);
    Object.defineProperty(HTMLMediaElement.prototype, "play", {
      configurable: true,
      value: play,
    });
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn().mockReturnValue("blob:voice-reply"),
    });
    fetchMock
      .mockResolvedValueOnce(completedResponse("A spoken answer."))
      .mockResolvedValueOnce(
        new Response(new Blob(["wav"]), {
          headers: { "Content-Type": "audio/wav" },
        }),
      );

    render(<ChatExperience />);
    fireEvent.click(screen.getByRole("button", { name: "Voice" }));
    sendMessage("Please speak your answer");

    await screen.findByRole("button", { name: "Replay voice reply" });
    fireEvent.click(screen.getByRole("button", { name: "Play voice reply" }));

    await screen.findByRole("button", { name: "Pause voice reply" });
    expect(play).toHaveBeenCalledTimes(2);
  });

  test("persists the selected theme", async () => {
    const { unmount } = render(<ChatExperience />);

    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(localStorage.getItem("theme")).toBe("dark");

    unmount();
    render(<ChatExperience />);
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Switch to light theme" }),
      ).toBeInTheDocument();
    });
  });
});
