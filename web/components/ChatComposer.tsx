"use client";

import { useState } from "react";

type ChatComposerProps = {
  disabled?: boolean;
  onSubmit: (message: string) => void;
};

export default function ChatComposer({
  disabled = false,
  onSubmit,
}: ChatComposerProps) {
  const [draft, setDraft] = useState("");

  function submit() {
    const message = draft.trim();
    if (!message || disabled) {
      return;
    }
    onSubmit(message);
    setDraft("");
  }

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label className="sr-only" htmlFor="chat-message">
        Message your interviewer
      </label>
      <textarea
        id="chat-message"
        aria-label="Message your interviewer"
        autoComplete="off"
        placeholder="Ask interview questions..."
        rows={1}
        value={draft}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            submit();
          }
        }}
      />
      <button
        className="send-button"
        type="submit"
        aria-label="Send message"
        disabled={disabled || !draft.trim()}
      >
        <svg aria-hidden="true" viewBox="0 0 24 24">
          <path d="M5 12h14M13 5l7 7-7 7" />
        </svg>
      </button>
      <p className="composer-hint">Press Enter to send · Shift + Enter for a new line</p>
    </form>
  );
}
