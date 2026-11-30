import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { POST } from "./route";

describe("POST /api/chat/stream", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    process.env.API_BASE_URL = "http://api:8000";
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    delete process.env.API_BASE_URL;
    vi.unstubAllGlobals();
  });

  test("forwards the chat body and preserves the streamed response", async () => {
    const body = JSON.stringify({
      mode: "Text",
      messages: [{ role: "user", content: "Hello" }],
    });
    fetchMock.mockResolvedValueOnce(
      new Response('event: complete\ndata: {"content":"Hi"}\n\n', {
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const response = await POST(
      new Request("http://localhost/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      }),
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(String(url)).toBe("http://api:8000/chat/stream");
    expect(options?.method).toBe("POST");
    expect(new Headers(options?.headers).get("content-type")).toBe(
      "application/json",
    );
    expect(new TextDecoder().decode(options?.body as ArrayBuffer)).toBe(body);
    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toBe("text/event-stream");
    await expect(response.text()).resolves.toBe(
      'event: complete\ndata: {"content":"Hi"}\n\n',
    );
  });

  test("preserves upstream error status and body", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Unavailable" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const response = await POST(
      new Request("http://localhost/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "Text", messages: [] }),
      }),
    );

    expect(response.status).toBe(503);
    await expect(response.json()).resolves.toEqual({ detail: "Unavailable" });
  });

  test("returns an explicit error when API_BASE_URL is missing", async () => {
    delete process.env.API_BASE_URL;

    const response = await POST(
      new Request("http://localhost/api/chat/stream", {
        method: "POST",
        body: JSON.stringify({ mode: "Text", messages: [] }),
      }),
    );

    expect(response.status).toBe(500);
    await expect(response.json()).resolves.toEqual({
      detail: "The API service is not configured.",
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("rejects unsupported API_BASE_URL schemes", async () => {
    process.env.API_BASE_URL = "ftp://api:8000";

    const response = await POST(
      new Request("http://localhost/api/chat/stream", {
        method: "POST",
        body: JSON.stringify({ mode: "Text", messages: [] }),
      }),
    );

    expect(response.status).toBe(500);
    await expect(response.json()).resolves.toEqual({
      detail: "API_BASE_URL must use HTTP or HTTPS.",
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("returns an explicit error when the Python API cannot be reached", async () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    fetchMock.mockRejectedValueOnce(new Error("connection refused"));

    const response = await POST(
      new Request("http://localhost/api/chat/stream", {
        method: "POST",
        body: JSON.stringify({ mode: "Text", messages: [] }),
      }),
    );

    expect(response.status).toBe(502);
    await expect(response.json()).resolves.toEqual({
      detail: "The Python API service is unavailable.",
    });
    expect(consoleError).toHaveBeenCalledOnce();
    consoleError.mockRestore();
  });
});
