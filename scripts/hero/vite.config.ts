import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Relative asset paths: scripts/docs_hero.py serves dist/ to Playwright from a local route.
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
});
