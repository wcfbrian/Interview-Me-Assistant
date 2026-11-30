"use client";

import { useEffect, useRef, useState } from "react";
import { readApiError } from "@/lib/api-error";

type VoiceRecorderProps = {
  onTranscript: (transcript: string) => void;
};

export default function VoiceRecorder({ onTranscript }: VoiceRecorderProps) {
  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(
    () => () => {
      const recorder = recorderRef.current;
      if (recorder?.state === "recording") {
        recorder.stop();
      }
      recorder?.stream.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  async function transcribeAudio(blob: Blob) {
    const formData = new FormData();
    formData.append("audio", blob, "recording.webm");

    try {
      const response = await fetch("/api/voice/transcribe", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(
          await readApiError(response, "The recording could not be transcribed."),
        );
      }

      const payload: unknown = await response.json();
      if (
        !payload ||
        typeof payload !== "object" ||
        !("transcript" in payload) ||
        typeof payload.transcript !== "string" ||
        !payload.transcript.trim()
      ) {
        throw new Error("No speech was detected. Please try recording again.");
      }

      setError(null);
      onTranscript(payload.transcript.trim());
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "The recording could not be transcribed. Please try again.",
      );
    } finally {
      setTranscribing(false);
    }
  }

  async function startRecording() {
    setError(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone recording is not available in this browser.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };
      recorder.onerror = () => {
        stream.getTracks().forEach((track) => track.stop());
        setRecording(false);
        setError("The recording stopped unexpectedly. Please try again.");
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const audio = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        setRecording(false);
        setTranscribing(true);
        void transcribeAudio(audio);
      };
      recorder.start();
      setRecording(true);
    } catch (caught) {
      setRecording(false);
      setError(
        caught instanceof Error
          ? caught.message
          : "The microphone could not be started. Please try again.",
      );
    }
  }

  function stopRecording() {
    const recorder = recorderRef.current;
    if (recorder?.state === "recording") {
      recorder.stop();
    }
  }

  return (
    <div className="voice-recorder">
      {recording ? (
        <button
          className="record-button is-recording"
          type="button"
          onClick={stopRecording}
        >
          <span className="record-indicator" aria-hidden="true" />
          Stop recording
        </button>
      ) : (
        <button
          className="record-button"
          type="button"
          onClick={() => void startRecording()}
          disabled={transcribing}
        >
          <svg aria-hidden="true" viewBox="0 0 24 24">
            <path d="M12 15a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Z" />
            <path d="M19 11a7 7 0 0 1-14 0M12 18v4m-4 0h8" />
          </svg>
          {transcribing ? "Transcribing audio…" : "Start voice recording"}
        </button>
      )}
      {recording && (
        <span className="recording-status" role="status">
          Recording — select stop when you’re finished
        </span>
      )}
      {transcribing && (
        <span className="recording-status" role="status">
          Transcribing your answer…
        </span>
      )}
      {error && (
        <div className="voice-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            aria-label="Dismiss transcription error"
            onClick={() => setError(null)}
          >
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
