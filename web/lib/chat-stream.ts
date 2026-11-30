import { readApiError } from "./api-error";
import type { ChatStreamEvent } from "./types";

function decodeEvent(
  eventName: string,
  dataLines: string[],
): ChatStreamEvent | undefined {
  if (dataLines.length === 0) {
    return undefined;
  }

  let payload: unknown;
  try {
    payload = JSON.parse(dataLines.join("\n"));
  } catch {
    throw new Error("The assistant returned an invalid response.");
  }

  if (!payload || typeof payload !== "object") {
    throw new Error("The assistant returned an invalid response.");
  }

  if (eventName === "token" && "text" in payload && typeof payload.text === "string") {
    return { type: "token", text: payload.text };
  }
  if (
    eventName === "complete" &&
    "content" in payload &&
    typeof payload.content === "string"
  ) {
    return { type: "complete", content: payload.content };
  }
  if (
    eventName === "error" &&
    "message" in payload &&
    typeof payload.message === "string"
  ) {
    return { type: "error", message: payload.message };
  }

  throw new Error("The assistant returned an invalid response.");
}

export async function* readChatStream(
  response: Response,
): AsyncGenerator<ChatStreamEvent> {
  if (!response.ok) {
    throw new Error(
      await readApiError(response, "The assistant could not complete this response."),
    );
  }
  if (!response.body) {
    throw new Error("The assistant returned an empty response.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventName = "message";
  let dataLines: string[] = [];

  const processLine = (line: string): ChatStreamEvent | undefined => {
    if (line === "") {
      const event = decodeEvent(eventName, dataLines);
      eventName = "message";
      dataLines = [];
      return event;
    }
    if (line.startsWith(":")) {
      return undefined;
    }

    const separator = line.indexOf(":");
    const field = separator < 0 ? line : line.slice(0, separator);
    const value = separator < 0 ? "" : line.slice(separator + 1).replace(/^ /, "");
    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
    return undefined;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });

      let newlineIndex = buffer.indexOf("\n");
      while (newlineIndex >= 0) {
        const line = buffer.slice(0, newlineIndex).replace(/\r$/, "");
        buffer = buffer.slice(newlineIndex + 1);
        const event = processLine(line);
        if (event) {
          yield event;
        }
        newlineIndex = buffer.indexOf("\n");
      }

      if (done) {
        break;
      }
    }

    if (buffer) {
      const event = processLine(buffer.replace(/\r$/, ""));
      if (event) {
        yield event;
      }
    }
    const finalEvent = decodeEvent(eventName, dataLines);
    if (finalEvent) {
      yield finalEvent;
    }
  } finally {
    reader.releaseLock();
  }
}
