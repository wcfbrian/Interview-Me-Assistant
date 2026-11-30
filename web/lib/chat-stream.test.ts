import { describe, expect, test } from "vitest";
import { readChatStream } from "./chat-stream";

async function collectEvents(response: Response) {
  const events = [];
  for await (const event of readChatStream(response)) {
    events.push(event);
  }
  return events;
}

function streamResponse(chunks: string[]) {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(encoder.encode(chunk));
        }
        controller.close();
      },
    }),
    { headers: { "Content-Type": "text/event-stream" } },
  );
}

describe("readChatStream", () => {
  test("handles events split across response chunks", async () => {
    const response = streamResponse([
      "event: tok",
      'en\ndata: {"text":"Hello"}\n\n',
      "event: complete\ndata: {",
      '"content":"Hello there"}\n\n',
    ]);

    await expect(collectEvents(response)).resolves.toEqual([
      { type: "token", text: "Hello" },
      { type: "complete", content: "Hello there" },
    ]);
  });

  test("yields completion content when no token event arrives", async () => {
    const response = streamResponse([
      'event: complete\ndata: {"content":"Hello there"}\n\n',
    ]);

    await expect(collectEvents(response)).resolves.toEqual([
      { type: "complete", content: "Hello there" },
    ]);
  });

  test("surfaces an error event", async () => {
    const response = streamResponse([
      'event: error\ndata: {"message":"Try again"}\n\n',
    ]);

    await expect(collectEvents(response)).resolves.toEqual([
      { type: "error", message: "Try again" },
    ]);
  });

  test("rejects unsuccessful HTTP responses with the API error", async () => {
    const response = new Response(JSON.stringify({ detail: "API unavailable" }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });

    await expect(collectEvents(response)).rejects.toThrow("API unavailable");
  });
});
