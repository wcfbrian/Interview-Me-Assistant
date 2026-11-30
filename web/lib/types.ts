export type ChatMode = "Text" | "Voice";

export type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

export type ChatStreamEvent =
  | { type: "token"; text: string }
  | { type: "complete"; content: string }
  | { type: "error"; message: string };
