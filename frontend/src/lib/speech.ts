// Speech output (browser SpeechSynthesis, offline voices where the OS provides them) and
// microphone recording for /api/speech/transcribe. Audio is held in memory only.
import { media } from "./media";
import type { LanguageCode } from "./types";

export function speak(text: string, lang: LanguageCode = "en", rate = 1): boolean {
  if (!("speechSynthesis" in window) || !text.trim()) return false;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "ta" ? "ta-IN" : "en-IN";
  u.rate = rate;
  const voice = window.speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith(lang));
  if (voice) u.voice = voice;
  window.speechSynthesis.speak(u);
  return true;
}

export function stopSpeaking() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

export class AudioRecorder {
  private rec: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private timer: number | undefined;

  async start(maxMs = 30_000): Promise<void> {
    const stream = await media.acquireMicrophone();
    const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg"].find((m) => MediaRecorder.isTypeSupported(m));
    this.chunks = [];
    this.rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    this.rec.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.rec.start();
    this.timer = window.setTimeout(() => this.rec?.state === "recording" && this.rec.stop(), maxMs);
  }

  /** Stops recording, releases the microphone and returns the recorded clip. */
  stop(): Promise<Blob> {
    return new Promise((resolve, reject) => {
      const rec = this.rec;
      window.clearTimeout(this.timer);
      if (!rec) return reject(new Error("not recording"));
      rec.onstop = () => {
        media.releaseMicrophone();
        this.rec = null;
        resolve(new Blob(this.chunks, { type: rec.mimeType || "audio/webm" }));
      };
      if (rec.state === "recording") rec.stop(); else rec.onstop?.(new Event("stop"));
    });
  }

  cancel() {
    window.clearTimeout(this.timer);
    if (this.rec?.state === "recording") this.rec.stop();
    this.rec = null;
    media.releaseMicrophone();
  }
}
