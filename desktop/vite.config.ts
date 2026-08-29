import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const debug = mode === "development";
  return {
    plugins: [react()],
    clearScreen: false,
    server: {
      port: 1420,
      strictPort: true,
      host: "127.0.0.1",
    },
    envPrefix: ["VITE_", "TAURI_ENV_"],
    build: {
      target: ["es2022", "safari15"],
      minify: debug ? false : "esbuild",
      sourcemap: debug,
    },
  };
});
