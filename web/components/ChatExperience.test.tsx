import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import ChatExperience from "./ChatExperience";

function sseResponse(events: string[]) {
  return new Response(
    events.map((event) => `event: ${event}\n\n`).join(""),
    { headers: { "Content-Type": "text/event-stream" } },
  );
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
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test("welcomes interviewers and suggests interviewer-style questions", () => {
    render(<ChatExperience />);

    expect(
      screen.getByRole("heading", { name: "You're the interviewer." }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", {
        name: /ask me a behavioral interview question/i,
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /interview me for a specific role/i }),
    ).toBeInTheDocument();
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
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"A spoken answer."}']))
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

    resolveResponse(sseResponse(['complete\ndata: {"content":"Response complete."}']));
    expect(await screen.findByText("Response complete.")).toBeInTheDocument();
  });

  test("streams assistant tokens into the visible conversation", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(
              new TextEncoder().encode('event: token\ndata: {"text":"A strong start"}\n\n'),
            );
            setTimeout(() => {
              controller.enqueue(
                new TextEncoder().encode(
                  'event: complete\ndata: {"content":"A strong start to your answer."}\n\n',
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
      sseResponse(['complete\ndata: {"content":"Welcome, and good luck."}']),
    );

    render(<ChatExperience />);
    sendMessage("Hello");

    expect(await screen.findByText("Welcome, and good luck.")).toBeInTheDocument();
  });

  test("sends the complete ordered conversation on each turn", async () => {
    fetchMock
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"First answer"}']))
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"Second answer"}']));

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

    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).toEqual({
      mode: "Text",
      messages: [
        { role: "user", content: "First question" },
        { role: "assistant", content: "First answer" },
        { role: "user", content: "Follow-up question" },
      ],
    });
  });

  test("keeps typed chat available when Voice mode is selected", async () => {
    fetchMock
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"Text answer"}']))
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
      mode: "Voice",
      messages: [{ role: "user", content: "Can I still type?" }],
    });
  });

  test("keeps the text answer and offers retry when voice synthesis fails", async () => {
    fetchMock
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"Your answer is ready."}']))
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
      .mockResolvedValueOnce(sseResponse(['complete\ndata: {"content":"A spoken answer."}']))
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
