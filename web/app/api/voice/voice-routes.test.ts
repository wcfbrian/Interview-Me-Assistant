import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { POST as transcribe } from "./transcribe/route";
import { POST as synthesize } from "./synthesize/route";

describe("voice API routes", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    process.env.API_BASE_URL = "http://api:8000";
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    delete process.env.API_BASE_URL;
    vi.unstubAllGlobals();
  });

  test("forwards multipart audio and propagates transcription status", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Audio is too large." }), {
        status: 413,
        headers: { "Content-Type": "application/json" },
      }),
    );
    const boundary = "interview-assistant-audio-boundary";
    const body = [
      `--${boundary}`,
      'Content-Disposition: form-data; name="audio"; filename="recording.webm"',
      "Content-Type: audio/webm",
      "",
      "audio bytes",
      `--${boundary}--`,
      "",
    ].join("\r\n");

    const response = await transcribe(
      new Request("http://localhost/api/voice/transcribe", {
        method: "POST",
        headers: {
          "Content-Type": `multipart/form-data; boundary=${boundary}`,
        },
        body,
      }),
    );

    const [url, options] = fetchMock.mock.calls[0];
    expect(String(url)).toBe("http://api:8000/voice/transcribe");
    expect(new Headers(options?.headers).get("content-type")).toBe(
      `multipart/form-data; boundary=${boundary}`,
    );
    expect(new TextDecoder().decode(options?.body as ArrayBuffer)).toBe(body);
    expect(response.status).toBe(413);
    await expect(response.json()).resolves.toEqual({
      detail: "Audio is too large.",
    });
  });

  test("preserves synthesized audio content and media type", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(new Uint8Array([1, 2, 3]), {
        headers: { "Content-Type": "audio/wav" },
      }),
    );

    const response = await synthesize(
      new Request("http://localhost/api/voice/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: "Hello" }),
      }),
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(String(url)).toBe("http://api:8000/voice/synthesize");
    expect(options?.method).toBe("POST");
    expect(new Headers(options?.headers).get("content-type")).toBe(
      "application/json",
    );
    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toBe("audio/wav");
    await expect(response.arrayBuffer()).resolves.toEqual(
      new Uint8Array([1, 2, 3]).buffer,
    );
  });
});
