import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { cpSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

const STATIC = process.env.VITE_STATIC === "1";

// The static demo ships the snapshot from `roman-explorer export-demo` next to the app, so it
// runs from any plain file host. Vite bundles the onnxruntime-web WebAssembly itself.
function demoFiles(): Plugin {
  let outDir = "";
  return {
    name: "demo-files",
    apply: "build",
    configResolved(c) {
      outDir = resolve(c.root, c.build.outDir);
    },
    closeBundle() {
      const snapshot = resolve(__dirname, "demo-data");
      if (!existsSync(snapshot)) throw new Error("No demo-data/: run `uv run --group demo roman-explorer export-demo` first");
      cpSync(snapshot, resolve(outDir, "demo"), { recursive: true });
    },
  };
}

export default defineConfig({
  base: STATIC ? "./" : "/",
  plugins: [react(), tailwindcss(), ...(STATIC ? [demoFiles()] : [])],
  resolve: {
    alias: STATIC ? [] : [{ find: /^\.\/static\/client$/, replacement: resolve(__dirname, "src/lib/static/none.ts") }],
  },
  server: {
    port: 5173,
    proxy: { "/api": process.env.ROMAN_EXPLORER_API ?? "http://127.0.0.1:8790" },
  },
});
