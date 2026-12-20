// WebSocket client for /ws/recognition with reconnect, heartbeat and client-side backpressure.
import type { ClientMessage, LandmarkFrame, ServerMessage } from "./types";

export type SocketState = "connecting" | "open" | "reconnecting" | "closed" | "superseded";

export interface RecognitionSocketOptions {
  userId?: string;
  url?: string;
  /** Extra query parameters, e.g. { speak: "1" } to receive automatic-speech messages. */
  params?: Record<string, string>;
  onMessage: (m: ServerMessage) => void;
  onState?: (s: SocketState, info?: string) => void;
  maxBufferedBytes?: number; // frames are dropped (not queued) while the socket buffer exceeds this
}

export class RecognitionSocket {
  private ws: WebSocket | null = null;
  private retry = 0;
  private stopped = false;
  private heartbeat: number | undefined;
  private reconnectTimer: number | undefined;
  framesSent = 0;
  framesDroppedClient = 0;

  constructor(private opts: RecognitionSocketOptions) {}

  private get url() {
    if (this.opts.url) return this.opts.url;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const base = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/^http/, "ws") || `${proto}://${location.host}`;
    const query = new URLSearchParams({ ...(this.opts.params ?? {}), user_id: this.opts.userId ?? "local" });
    return `${base}/ws/recognition?${query.toString()}`;
  }

  connect() {
    this.stopped = false;
    this.opts.onState?.(this.retry ? "reconnecting" : "connecting");
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.retry = 0;
      this.opts.onState?.("open");
      this.heartbeat = window.setInterval(() => this.send({ type: "ping", t: Date.now() }), 15_000);
    };
    ws.onmessage = (ev) => {
      try { this.opts.onMessage(JSON.parse(ev.data) as ServerMessage); } catch { /* ignore malformed */ }
    };
    ws.onclose = (ev) => {
      window.clearInterval(this.heartbeat);
      if (ev.code === 4001) { // superseded by a newer session (e.g. another tab)
        this.stopped = true;
        this.opts.onState?.("superseded", ev.reason);
        return;
      }
      if (this.stopped) { this.opts.onState?.("closed"); return; }
      const delay = Math.min(10_000, 500 * 2 ** this.retry++);
      this.opts.onState?.("reconnecting", `retry in ${Math.round(delay / 1000)}s`);
      this.reconnectTimer = window.setTimeout(() => this.connect(), delay);
    };
  }

  send(msg: ClientMessage): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  /** Sends a frame unless the socket is congested; returns false if the frame was dropped. */
  sendFrame(frame: LandmarkFrame): boolean {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || ws.bufferedAmount > (this.opts.maxBufferedBytes ?? 64_000)) {
      this.framesDroppedClient++;
      return false;
    }
    ws.send(JSON.stringify({ type: "frame", frame }));
    this.framesSent++;
    return true;
  }

  close() {
    this.stopped = true;
    window.clearInterval(this.heartbeat);
    window.clearTimeout(this.reconnectTimer);
    this.ws?.close(1000, "client closed");
    this.ws = null;
  }
}
