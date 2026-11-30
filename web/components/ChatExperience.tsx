"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import Link from "next/link";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import ChatComposer from "./ChatComposer";
import VoiceRecorder from "./VoiceRecorder";
import { readApiError } from "@/lib/api-error";
import { readChatStream } from "@/lib/chat-stream";
import type { ChatMessage, ChatMode } from "@/lib/types";

type VoiceReply =
  | { status: "loading"; messageIndex: number; text: string }
  | { status: "error"; messageIndex: number; text: string; error: string }
  | { status: "ready"; messageIndex: number; text: string; audioUrl: string };

const STARTER_PROMPTS = [
  "Ask me a behavioral interview question",
  "Interview me for a specific role",
];

type Theme = "light" | "dark";

function subscribeToTheme(onChange: () => void) {
  window.addEventListener("theme-change", onChange);
  window.addEventListener("storage", onChange);
  return () => {
    window.removeEventListener("theme-change", onChange);
    window.removeEventListener("storage", onChange);
  };
}

function getThemeSnapshot(): Theme {
  return localStorage.getItem("theme") === "dark" ? "dark" : "light";
}

function getServerThemeSnapshot(): Theme {
  return "light";
}

export default function ChatExperience() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [mode, setMode] = useState<ChatMode>("Text");
  const [composerKey, setComposerKey] = useState(0);
  const theme = useSyncExternalStore(
    subscribeToTheme,
    getThemeSnapshot,
    getServerThemeSnapshot,
  );
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [voiceReply, setVoiceReply] = useState<VoiceReply | null>(null);
  const [playbackNotice, setPlaybackNotice] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const audioUrlRef = useRef<string | null>(null);
  const endOfMessagesRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, voiceReply]);

  useEffect(() => {
    if (voiceReply?.status !== "ready") {
      return;
    }

    void Promise.resolve()
      .then(() => audioRef.current?.play())
      .catch(() => {
        setPlaybackNotice("Autoplay was blocked. Select replay to listen.");
      });
  }, [voiceReply]);

  useEffect(
    () => () => {
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
      }
    },
    [],
  );

  function updateAssistantMessage(index: number, content: string) {
    setMessages((current) =>
      current.map((message, messageIndex) =>
        messageIndex === index ? { ...message, content } : message,
      ),
    );
  }

  async function synthesizeReply(messageIndex: number, text: string) {
    setVoiceReply({ status: "loading", messageIndex, text });
    setPlaybackNotice(null);
    try {
      const response = await fetch("/api/voice/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!response.ok) {
        throw new Error(
          await readApiError(response, "Voice output is temporarily unavailable."),
        );
      }
      if (!response.headers.get("content-type")?.startsWith("audio/")) {
        throw new Error("The voice service returned an invalid audio response.");
      }

      const audio = await response.blob();
      if (!audio.size) {
        throw new Error("The voice service returned an empty audio response.");
      }
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
      }
      audioUrlRef.current = URL.createObjectURL(audio);
      setVoiceReply({
        status: "ready",
        messageIndex,
        text,
        audioUrl: audioUrlRef.current,
      });
    } catch (caught) {
      setVoiceReply({
        status: "error",
        messageIndex,
        text,
        error:
          caught instanceof Error
            ? caught.message
            : "Voice output is temporarily unavailable.",
      });
    }
  }

  async function submitMessage(content: string) {
    const prompt = content.trim();
    if (!prompt || sending) {
      return;
    }

    const history: ChatMessage[] = [...messages, { role: "user", content: prompt }];
    const assistantIndex = history.length;
    setMessages([...history, { role: "assistant", content: "" }]);
    setSending(true);
    setChatError(null);
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setVoiceReply(null);

    let completedContent: string | undefined;
    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, messages: history }),
      });

      let streamedContent = "";
      for await (const event of readChatStream(response)) {
        if (event.type === "token") {
          streamedContent += event.text;
          updateAssistantMessage(assistantIndex, streamedContent);
        } else if (event.type === "complete") {
          completedContent = event.content;
          updateAssistantMessage(assistantIndex, event.content);
        } else {
          setChatError(event.message);
          break;
        }
      }

      if (mode === "Voice" && completedContent !== undefined) {
        await synthesizeReply(assistantIndex, completedContent);
      }
    } catch (caught) {
      setChatError(
        caught instanceof Error
          ? caught.message
          : "The assistant could not complete this response. Please try again.",
      );
    } finally {
      setSending(false);
    }
  }

  async function replayVoiceReply() {
    try {
      await audioRef.current?.play();
      setPlaybackNotice(null);
    } catch {
      setPlaybackNotice("Playback could not start. Please try again.");
    }
  }

  function restartInterview() {
    if (sending) {
      return;
    }

    audioRef.current?.pause();
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setMessages([]);
    setChatError(null);
    setVoiceReply(null);
    setPlaybackNotice(null);
    setComposerKey((current) => current + 1);
  }

  function toggleTheme() {
    localStorage.setItem("theme", theme === "light" ? "dark" : "light");
    window.dispatchEvent(new Event("theme-change"));
  }

  return (
    <main className="app-shell" data-theme={theme}>
      <header className="topbar">
        <Link className="brand" href="/" aria-label="Interview Me home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32">
              <path d="M8 9.5h16M8 15.5h10M8 21.5h7" />
              <path d="M22 20.5 26 24v-8" />
            </svg>
          </span>
          <span>Interview Me</span>
        </Link>
        <button
          className="theme-toggle"
          type="button"
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
          onClick={toggleTheme}
        >
          {theme === "light" ? (
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M20.2 15.1A8.3 8.3 0 0 1 8.9 3.8 8.5 8.5 0 1 0 20.2 15.1Z" />
            </svg>
          ) : (
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" />
            </svg>
          )}
        </button>
      </header>

      <section className="chat-panel" aria-label="Interview practice chat">
        {messages.length === 0 ? (
          <div className="welcome">
            <span className="welcome-eyebrow">YOUR NEXT CHAPTER STARTS HERE</span>
            <h1>You&apos;re the interviewer.</h1>
            <p>
              I&apos;m your AI candidate. Ask me questions as you would in a real
              interview.
            </p>
            <div className="starter-prompts" aria-label="Suggested questions">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  type="button"
                  key={prompt}
                  disabled={sending}
                  onClick={() => void submitMessage(prompt)}
                >
                  {prompt}
                  <span aria-hidden="true">↗</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="conversation" role="log" aria-label="Conversation">
            <button
              className="restart-interview"
              type="button"
              disabled={sending}
              onClick={restartInterview}
            >
              Restart interview
            </button>
            {messages.map((message, index) => (
              <article
                className={`message message-${message.role}`}
                key={`${index}-${message.role}`}
                aria-label={message.role === "user" ? "Your message" : "Interviewer response"}
              >
                {message.role === "assistant" && (
                  <span className="assistant-avatar" aria-hidden="true">
                    I
                  </span>
                )}
                <div className="message-content">
                  {message.content ? (
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {message.content}
                    </ReactMarkdown>
                  ) : (
                    <span className="thinking-indicator" role="status">
                      Thinking…
                    </span>
                  )}
                  {voiceReply?.messageIndex === index && (
                    <div className="voice-reply">
                      {voiceReply.status === "loading" && (
                        <span role="status">Preparing your voice reply…</span>
                      )}
                      {voiceReply.status === "error" && (
                        <>
                          <span role="alert">
                            Voice reply unavailable: {voiceReply.error}
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              void synthesizeReply(
                                voiceReply.messageIndex,
                                voiceReply.text,
                              )
                            }
                          >
                            Retry voice reply
                          </button>
                        </>
                      )}
                      {voiceReply.status === "ready" && (
                        <>
                          <audio
                            className="sr-only"
                            ref={audioRef}
                            src={voiceReply.audioUrl}
                            aria-label="Voice reply audio"
                            preload="auto"
                          />
                          <button
                            type="button"
                            onClick={() => void replayVoiceReply()}
                          >
                            Replay voice reply
                          </button>
                          {playbackNotice && (
                            <span role="status">{playbackNotice}</span>
                          )}
                        </>
                      )}
                    </div>
                  )}
                </div>
              </article>
            ))}
            {chatError && (
              <p className="chat-error" role="alert">
                {chatError}
              </p>
            )}
            <div ref={endOfMessagesRef} />
          </div>
        )}

        <footer className="composer-dock">
          <div className="composer-tools">
            <div className="mode-selector" role="group" aria-label="Chat mode">
              {(["Text", "Voice"] as const).map((chatMode) => (
                <button
                  type="button"
                  key={chatMode}
                  aria-pressed={mode === chatMode}
                  className={mode === chatMode ? "is-selected" : ""}
                  onClick={() => setMode(chatMode)}
                >
                  {chatMode === "Voice" && (
                    <svg aria-hidden="true" viewBox="0 0 24 24">
                      <path d="M12 15a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Z" />
                      <path d="M19 11a7 7 0 0 1-14 0M12 18v4m-4 0h8" />
                    </svg>
                  )}
                  {chatMode}
                </button>
              ))}
            </div>
            {mode === "Voice" && (
              <VoiceRecorder
                onTranscript={(transcript) => void submitMessage(transcript)}
              />
            )}
          </div>
          <ChatComposer
            key={composerKey}
            disabled={sending}
            onSubmit={(text) => void submitMessage(text)}
          />
          <p className="privacy-note">
            Your conversation stays in this browser session.
          </p>
        </footer>
      </section>
    </main>
  );
}
