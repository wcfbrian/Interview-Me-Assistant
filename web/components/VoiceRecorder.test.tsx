import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import VoiceRecorder from "./VoiceRecorder";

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
    this.ondataavailable?.({ data: new Blob(["recorded audio"]) });
    this.onstop?.();
  }
}

function renderRecorder(onTranscript = vi.fn()) {
  function Harness() {
    const [transcript, setTranscript] = useState("");
    return (
      <>
        <VoiceRecorder
          onTranscript={(text) => {
            setTranscript(text);
            onTranscript(text);
          }}
        />
        <div role="status" aria-label="Transcript">
          {transcript}
        </div>
      </>
    );
  }
  render(<Harness />);
  return onTranscript;
}

describe("VoiceRecorder", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("MediaRecorder", MockMediaRecorder);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getTracks: () => [{ stop: vi.fn() }],
        }),
      },
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test("submits a successful transcript as a user message", async () => {
    const onTranscript = renderRecorder();
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ transcript: "I led a team of five." }), {
        headers: { "Content-Type": "application/json" },
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: "Start voice recording" }));
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Stop recording" }),
      ).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "Stop recording" }));

    await waitFor(() => {
      expect(onTranscript).toHaveBeenCalledWith("I led a team of five.");
    });
    expect(screen.getByRole("status", { name: "Transcript" })).toHaveTextContent(
      "I led a team of five.",
    );
    expect(fetchMock.mock.calls[0][0]).toBe("/api/voice/transcribe");
    const body = fetchMock.mock.calls[0][1]?.body as FormData;
    expect(body.get("audio")).toBeInstanceOf(File);
  });

  test("shows transcription errors and allows another recording", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "No speech was detected." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
    );
    renderRecorder();

    fireEvent.click(screen.getByRole("button", { name: "Start voice recording" }));
    await waitFor(() => expect(MockMediaRecorder.instance).toBeDefined());
    fireEvent.click(screen.getByRole("button", { name: "Stop recording" }));

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent("No speech was detected.");
    expect(
      screen.getByRole("button", { name: "Start voice recording" }),
    ).toBeInTheDocument();
  });
});
