import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { POST as synthesize } from "./synthesize/route";

describe("voice synthesis API route", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    process.env.API_BASE_URL = "http://api:8000";
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    delete process.env.API_BASE_URL;
    vi.unstubAllGlobals();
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
