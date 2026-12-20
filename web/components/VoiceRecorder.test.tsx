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

function renderRecorder(onAudio = vi.fn()) {
  function Harness() {
    return (
      <>
        <VoiceRecorder onAudio={onAudio} />
      </>
    );
  }
  render(<Harness />);
  return onAudio;
}

describe("VoiceRecorder", () => {
  beforeEach(() => {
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

  test("returns the recorded blob to its parent without a transcription request", async () => {
    const onAudio = renderRecorder();
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    fireEvent.click(screen.getByRole("button", { name: "Start voice recording" }));
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Stop recording" }),
      ).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "Stop recording" }));

    await waitFor(() => {
      expect(onAudio).toHaveBeenCalledOnce();
    });
    const [audio] = onAudio.mock.calls[0];
    expect(audio).toBeInstanceOf(Blob);
    await expect(audio.text()).resolves.toBe("recorded audio");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("shows microphone errors and allows another recording", async () => {
    vi.mocked(navigator.mediaDevices.getUserMedia).mockRejectedValueOnce(
      new Error("Microphone permission was denied."),
    );
    renderRecorder();

    fireEvent.click(screen.getByRole("button", { name: "Start voice recording" }));

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent("Microphone permission was denied.");
    expect(
      screen.getByRole("button", { name: "Start voice recording" }),
    ).toBeInTheDocument();
  });
});
