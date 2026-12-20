export type ChatMode = "Text" | "Voice";

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
};
