import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// In development the backend is proxied, so the browser talks to one origin (no CORS needed).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", ""); // "." = frontend dir (vite runs from here)
  const backend = env.VITE_BACKEND_URL || "http://127.0.0.1:8000";
  return {
    plugins: [react()],
    server: {
      host: "127.0.0.1",
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": { target: backend, changeOrigin: true },
        "/media/signs": { target: backend, changeOrigin: true }, // not "/media": that would also catch /mediapipe
        "/ws": { target: backend.replace(/^http/, "ws"), ws: true, changeOrigin: true },
      },
    },
  };
});
