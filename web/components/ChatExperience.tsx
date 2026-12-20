"use client";

import { HttpAgent, type AudioPart, type Message, type AgentSubscriber } from "@ag-ui/client";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import ChatComposer from "./ChatComposer";
import VoiceRecorder from "./VoiceRecorder";
import { readApiError } from "@/lib/api-error";
import type { ChatMessage, ChatMode } from "@/lib/types";

type VoiceReply =
  | { status: "loading"; messageIndex: number; text: string }
  | { status: "error"; messageIndex: number; text: string; error: string }
  | { status: "ready"; messageIndex: number; text: string };

type VoiceTurn = {
  messageIndex: number;
  controller: AbortController;
  streamedText: string;
  enqueuedLength: number;
  fullText: string;
  pendingSegments: string[];
  processing: boolean;
  finalized: boolean;
  failed: boolean;
  errorMessage: string | undefined;
  audioUrls: string[];
  playbackIndex: number;
  outstandingSegments: number;
  capacityWaiters: Array<() => void>;
  isPlaying: boolean;
  isPaused: boolean;
  playbackBlocked: boolean;
};

const STARTER_PROMPTS = [
  "Hi, what is your name?",
  "Tell me your story.",
];

const MAX_ACTIVE_VOICE_SEGMENTS = 3;

type Theme = "light" | "dark";

function extractCompleteSentences(text: string) {
  const sentences: string[] = [];
  let sentenceStart = 0;
  let consumedLength = 0;
  let index = 0;

  while (index < text.length) {
    if (!".!?".includes(text[index])) {
      index += 1;
      continue;
    }

    let sentenceEnd = index + 1;
    while (
      sentenceEnd < text.length &&
      `"'\u2019\u201d)]}`.includes(text[sentenceEnd])
    ) {
      sentenceEnd += 1;
    }

    const candidate = text.slice(sentenceStart, sentenceEnd);
    if (
      text[index] === "." &&
      /(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e)\.|\b[a-z]\.)$/i.test(
        candidate,
      )
    ) {
      index += 1;
      continue;
    }

    if (sentenceEnd < text.length && /\s/.test(text[sentenceEnd])) {
      const sentence = candidate.trim();
      if (sentence) {
        sentences.push(sentence);
      }

      let nextSentenceStart = sentenceEnd;
      while (nextSentenceStart < text.length && /\s/.test(text[nextSentenceStart])) {
        nextSentenceStart += 1;
      }
      sentenceStart = nextSentenceStart;
      consumedLength = nextSentenceStart;
      index = nextSentenceStart;
      continue;
    }

    index += 1;
  }

  return {
    sentences,
    consumedLength,
  };
}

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

function bytesToBase64(bytes: Uint8Array) {
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(
      ...bytes.subarray(offset, offset + chunkSize),
    );
  }
  return btoa(binary);
}

async function encodeAudioPart(audio: Blob): Promise<AudioPart> {
  if (!audio.type.startsWith("audio/")) {
    throw new Error("The recording has an unsupported audio format.");
  }
  return {
    type: "audio",
    source: {
      type: "data",
      value: bytesToBase64(new Uint8Array(await audio.arrayBuffer())),
      mimeType: audio.type,
    },
  };
}

function toChatMessages(messages: Message[]): ChatMessage[] {
  return messages.map((message) => {
    if (
      (message.role !== "user" && message.role !== "assistant") ||
      typeof message.content !== "string"
    ) {
      throw new Error("The assistant returned an invalid response.");
    }
    return {
      id: message.id,
      role: message.role,
      content: message.content,
    };
  });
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
  const [isVoiceReplyPlaying, setIsVoiceReplyPlaying] = useState(false);
  const [hasVoiceAudio, setHasVoiceAudio] = useState(false);
  const audioRef = useRef<HTMLAudioElement>(null);
  const voiceTurnRef = useRef<VoiceTurn | null>(null);
  const chatControllerRef = useRef<AbortController | null>(null);
  const threadIdRef = useRef<string | null>(null);
  const endOfMessagesRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, voiceReply]);

  useEffect(
    () => () => {
      chatControllerRef.current?.abort();
      const turn = voiceTurnRef.current;
      if (turn) {
        voiceTurnRef.current = null;
        turn.controller.abort();
        audioRef.current?.pause();
        audioRef.current?.removeAttribute("src");
        turn.audioUrls.forEach((audioUrl) => URL.revokeObjectURL(audioUrl));
        turn.capacityWaiters.splice(0).forEach((resolve) => resolve());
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

  function removeAssistantMessage(id: string) {
    setMessages((current) => current.filter((message) => message.id !== id));
  }

  function cancelVoiceTurn() {
    const turn = voiceTurnRef.current;
    if (!turn) {
      return;
    }

    voiceTurnRef.current = null;
    turn.controller.abort();
    audioRef.current?.pause();
    audioRef.current?.removeAttribute("src");
    turn.audioUrls.forEach((audioUrl) => URL.revokeObjectURL(audioUrl));
    turn.capacityWaiters.splice(0).forEach((resolve) => resolve());
    setIsVoiceReplyPlaying(false);
    setHasVoiceAudio(false);
  }

  function startVoicePlayback(turn: VoiceTurn) {
    const audio = audioRef.current;
    if (
      voiceTurnRef.current !== turn ||
      turn.controller.signal.aborted ||
      turn.isPlaying ||
      turn.isPaused ||
      !audio
    ) {
      return;
    }

    turn.isPlaying = true;
    setIsVoiceReplyPlaying(true);
    try {
      void Promise.resolve(audio.play()).catch(() => {
        if (voiceTurnRef.current !== turn) {
          return;
        }
        turn.isPlaying = false;
        turn.playbackBlocked = true;
        setIsVoiceReplyPlaying(false);
        setPlaybackNotice("Autoplay was blocked. Select play to continue.");
      });
    } catch {
      turn.isPlaying = false;
      turn.playbackBlocked = true;
      setIsVoiceReplyPlaying(false);
      setPlaybackNotice("Autoplay was blocked. Select play to continue.");
    }
  }

  function playNextVoiceSegment(turn: VoiceTurn) {
    if (
      voiceTurnRef.current !== turn ||
      turn.controller.signal.aborted ||
      turn.isPlaying ||
      turn.isPaused ||
      turn.playbackBlocked
    ) {
      return;
    }

    const audioUrl = turn.audioUrls[turn.playbackIndex];
    const audio = audioRef.current;
    if (!audioUrl || !audio) {
      return;
    }

    audio.src = audioUrl;
    audio.currentTime = 0;
    startVoicePlayback(turn);
  }

  function handleVoiceSegmentEnded() {
    const turn = voiceTurnRef.current;
    if (!turn || !turn.isPlaying) {
      return;
    }

    turn.isPlaying = false;
    turn.isPaused = false;
    setIsVoiceReplyPlaying(false);
    turn.playbackIndex += 1;
    turn.outstandingSegments = Math.max(0, turn.outstandingSegments - 1);
    turn.capacityWaiters.splice(0).forEach((resolve) => resolve());
    playNextVoiceSegment(turn);
  }

  function finishVoiceSynthesis(turn: VoiceTurn) {
    if (
      voiceTurnRef.current !== turn ||
      !turn.finalized ||
      turn.failed ||
      turn.processing ||
      turn.pendingSegments.length
    ) {
      return;
    }

    if (!turn.audioUrls.length) {
      setVoiceReply({
        status: "error",
        messageIndex: turn.messageIndex,
        text: turn.fullText,
        error: "The voice service returned no audio. Please try again.",
      });
      return;
    }

    setVoiceReply({
      status: "ready",
      messageIndex: turn.messageIndex,
      text: turn.fullText,
    });
  }

  async function waitForVoiceCapacity(turn: VoiceTurn) {
    while (
      turn.outstandingSegments >= MAX_ACTIVE_VOICE_SEGMENTS &&
      voiceTurnRef.current === turn &&
      !turn.controller.signal.aborted &&
      !turn.failed
    ) {
      await new Promise<void>((resolve) => {
        turn.capacityWaiters.push(resolve);
      });
    }

    return (
      voiceTurnRef.current === turn &&
      !turn.controller.signal.aborted &&
      !turn.failed
    );
  }

  async function processVoiceQueue(turn: VoiceTurn) {
    if (turn.processing || voiceTurnRef.current !== turn) {
      return;
    }

    turn.processing = true;
    try {
      while (
        turn.pendingSegments.length &&
        voiceTurnRef.current === turn &&
        !turn.controller.signal.aborted
      ) {
        if (!(await waitForVoiceCapacity(turn))) {
          break;
        }

        const text = turn.pendingSegments.shift()!;
        turn.outstandingSegments += 1;
        const response = await fetch("/api/voice/synthesize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
          signal: turn.controller.signal,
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
        if (
          voiceTurnRef.current !== turn ||
          turn.controller.signal.aborted
        ) {
          return;
        }

        turn.audioUrls.push(URL.createObjectURL(audio));
        setHasVoiceAudio(true);
        playNextVoiceSegment(turn);
      }
    } catch (caught) {
      if (
        voiceTurnRef.current !== turn ||
        turn.controller.signal.aborted
      ) {
        return;
      }

      turn.failed = true;
      turn.errorMessage =
        caught instanceof Error
          ? caught.message
          : "Voice output is temporarily unavailable.";
      turn.pendingSegments = [];
      turn.capacityWaiters.splice(0).forEach((resolve) => resolve());
      setVoiceReply({
        status: "error",
        messageIndex: turn.messageIndex,
        text: turn.fullText || turn.streamedText,
        error: turn.errorMessage,
      });
    } finally {
      turn.processing = false;
      finishVoiceSynthesis(turn);
    }
  }

  function enqueueVoiceSegment(turn: VoiceTurn, text: string) {
    const segment = text.trim();
    if (!segment || turn.failed || voiceTurnRef.current !== turn) {
      return false;
    }

    turn.pendingSegments.push(segment);
    void processVoiceQueue(turn);
    return true;
  }

  function createVoiceTurn(messageIndex: number, text = "") {
    const turn: VoiceTurn = {
      messageIndex,
      controller: new AbortController(),
      streamedText: "",
      enqueuedLength: 0,
      fullText: text,
      pendingSegments: [],
      processing: false,
      finalized: false,
      failed: false,
      errorMessage: undefined,
      audioUrls: [],
      playbackIndex: 0,
      outstandingSegments: 0,
      capacityWaiters: [],
      isPlaying: false,
      isPaused: false,
      playbackBlocked: false,
    };
    voiceTurnRef.current = turn;
    setVoiceReply({ status: "loading", messageIndex, text });
    setIsVoiceReplyPlaying(false);
    setHasVoiceAudio(false);
    setPlaybackNotice(null);
    return turn;
  }

  function queueStreamedSentences(turn: VoiceTurn, text: string) {
    turn.streamedText += text;
    const pendingText = turn.streamedText.slice(turn.enqueuedLength);
    const { sentences, consumedLength } = extractCompleteSentences(pendingText);
    turn.enqueuedLength += consumedLength;
    for (const sentence of sentences) {
      if (!enqueueVoiceSegment(turn, sentence)) {
        break;
      }
    }
  }

  async function finalizeVoiceTurn(turn: VoiceTurn, text: string) {
    const queuedPrefix = turn.streamedText.slice(0, turn.enqueuedLength);
    if (!text.startsWith(queuedPrefix)) {
      cancelVoiceTurn();
      setVoiceReply({
        status: "error",
        messageIndex: turn.messageIndex,
        text,
        error: "The streamed response changed before voice playback. Please retry.",
      });
      return;
    }

    turn.fullText = text;
    turn.finalized = true;
    if (turn.failed) {
      setVoiceReply({
        status: "error",
        messageIndex: turn.messageIndex,
        text,
        error: turn.errorMessage ?? "Voice output is temporarily unavailable.",
      });
      return;
    }

    enqueueVoiceSegment(turn, text.slice(queuedPrefix.length));
    finishVoiceSynthesis(turn);
  }

  async function retryVoiceReply(messageIndex: number, text: string) {
    cancelVoiceTurn();
    const turn = createVoiceTurn(messageIndex, text);
    turn.finalized = true;
    enqueueVoiceSegment(turn, text);
    finishVoiceSynthesis(turn);
  }

  async function submitMessage(content: string, audio?: Blob) {
    const prompt = content.trim();
    if ((!prompt && !audio) || sending) {
      return;
    }

    cancelVoiceTurn();
    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: audio ? "Voice message" : prompt,
    };
    const history = [...messages, userMessage];
    let assistantIndex = history.length;
    const assistantId = crypto.randomUUID();
    setMessages([
      ...history,
      { id: assistantId, role: "assistant", content: "" },
    ]);
    setSending(true);
    setChatError(null);
    setVoiceReply(null);
    const chatController = new AbortController();
    chatControllerRef.current = chatController;
    const voiceTurn = mode === "Voice" ? createVoiceTurn(assistantIndex) : null;

    let streamedContent = "";
    try {
      const threadId = threadIdRef.current ?? crypto.randomUUID();
      threadIdRef.current = threadId;
      const requestMessages: Message[] = [
        ...messages,
        {
          id: userMessage.id,
          role: "user",
          content: audio ? [await encodeAudioPart(audio)] : prompt,
        },
      ];
      let terminalEventReceived = false;
      let runError: string | undefined;
      const subscriber: AgentSubscriber = {
        onMessagesSnapshotEvent: ({ event }) => {
          const transcript = toChatMessages(event.messages);
          assistantIndex = transcript.length;
          setMessages([
            ...transcript,
            { id: assistantId, role: "assistant", content: "" },
          ]);
        },
        onTextMessageContentEvent: ({ event }) => {
          streamedContent += event.delta;
          updateAssistantMessage(assistantIndex, streamedContent);
          if (voiceTurn) {
            queueStreamedSentences(voiceTurn, event.delta);
          }
        },
        onRunFinishedEvent: () => {
          terminalEventReceived = true;
        },
        onRunErrorEvent: ({ event }) => {
          terminalEventReceived = true;
          runError = event.message;
        },
      };
      const agent = new HttpAgent({
        url: "/api/agent",
        threadId,
        initialMessages: requestMessages,
        fetch: async (url, init) => {
          const response = await fetch(url, init);
          if (!response.ok) {
            throw new Error(
              await readApiError(
                response,
                "The assistant could not complete this response.",
              ),
            );
          }
          return response;
        },
      });
      await agent.runAgent(
        {
          runId: crypto.randomUUID(),
          forwardedProps: { mode },
          abortController: chatController,
        },
        subscriber,
      );
      if (!terminalEventReceived) {
        throw new Error("The assistant returned an incomplete response.");
      }
      if (runError !== undefined) {
        setChatError(runError);
        removeAssistantMessage(assistantId);
        cancelVoiceTurn();
        setVoiceReply(null);
        return;
      }

      if (voiceTurn && voiceTurnRef.current === voiceTurn) {
        await finalizeVoiceTurn(voiceTurn, streamedContent);
      }
    } catch (caught) {
      if (!chatController.signal.aborted) {
        setChatError(
          caught instanceof Error
            ? caught.message
            : "The assistant could not complete this response. Please try again.",
        );
        removeAssistantMessage(assistantId);
        cancelVoiceTurn();
        setVoiceReply(null);
      }
    } finally {
      if (chatControllerRef.current === chatController) {
        chatControllerRef.current = null;
      }
      if (!chatController.signal.aborted) {
        setSending(false);
      }
    }
  }

  async function replayVoiceReply() {
    const turn = voiceTurnRef.current;
    if (!turn?.audioUrls.length) {
      return;
    }

    audioRef.current?.pause();
    turn.isPlaying = false;
    turn.isPaused = false;
    setIsVoiceReplyPlaying(false);
    turn.playbackIndex = 0;
    turn.playbackBlocked = false;
    setPlaybackNotice(null);
    playNextVoiceSegment(turn);
  }

  function toggleVoiceReplyPlayback() {
    const turn = voiceTurnRef.current;
    const audio = audioRef.current;
    if (!turn || !audio || !turn.audioUrls.length) {
      return;
    }

    setPlaybackNotice(null);
    if (turn.isPlaying) {
      turn.isPlaying = false;
      turn.isPaused = true;
      audio.pause();
      setIsVoiceReplyPlaying(false);
      return;
    }

    turn.isPaused = false;
    turn.playbackBlocked = false;
    if (turn.playbackIndex >= turn.audioUrls.length) {
      turn.playbackIndex = 0;
      playNextVoiceSegment(turn);
      return;
    }
    startVoicePlayback(turn);
  }

  function restartInterview() {
    if (sending) {
      return;
    }

    cancelVoiceTurn();
    setMessages([]);
    threadIdRef.current = null;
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
        <button
          className="brand"
          type="button"
          aria-label="Restart interview"
          disabled={sending}
          onClick={restartInterview}
        >
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32">
              <path d="M8 9.5h16M8 15.5h10M8 21.5h7" />
              <path d="M22 20.5 26 24v-8" />
            </svg>
          </span>
          <span>Talk With Me</span>
        </button>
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
                      <audio
                        className="sr-only"
                        ref={audioRef}
                        aria-label="Voice reply audio"
                        preload="auto"
                        onEnded={handleVoiceSegmentEnded}
                      />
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
                              void retryVoiceReply(
                                voiceReply.messageIndex,
                                voiceReply.text,
                              )
                            }
                          >
                            Retry voice reply
                          </button>
                        </>
                      )}
                      {(voiceReply.status === "ready" || hasVoiceAudio) && (
                        <>
                          <button
                            type="button"
                            aria-label={
                              isVoiceReplyPlaying
                                ? "Pause voice reply"
                                : "Play voice reply"
                            }
                            onClick={toggleVoiceReplyPlayback}
                          >
                            <svg aria-hidden="true" viewBox="0 0 24 24">
                              {isVoiceReplyPlaying ? (
                                <path d="M9 5v14m6-14v14" />
                              ) : (
                                <path d="M8 5v14l11-7z" />
                              )}
                            </svg>
                            <span>{isVoiceReplyPlaying ? "Pause" : "Play"}</span>
                          </button>
                          <button
                            type="button"
                            aria-label="Replay voice reply"
                            onClick={() => void replayVoiceReply()}
                          >
                            <svg
                              className="replay-icon"
                              aria-hidden="true"
                              viewBox="0 0 24 24"
                            >
                              <path d="M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6a6 6 0 0 1-10.39 4.1l-1.42 1.42A8 8 0 1 0 12 5z" />
                            </svg>
                            <span>Replay</span>
                          </button>
                        </>
                      )}
                      {playbackNotice && (
                        <span role="status">{playbackNotice}</span>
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
                onAudio={(audio) => void submitMessage("", audio)}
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
