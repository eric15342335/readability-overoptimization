import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Hero } from "./Hero";
import "./index.css";

const params = new URLSearchParams(location.search);
document.documentElement.classList.toggle("dark", params.get("theme") === "dark");
const social = params.has("social");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {social ? (
      <div id="shot" className="flex h-[640px] w-[1280px] items-center justify-center bg-white">
        <Hero />
      </div>
    ) : (
      <div id="shot" className="w-[1200px]">
        <Hero />
      </div>
    )}
  </StrictMode>,
);

declare global {
  interface Window {
    heroReady?: boolean;
  }
}
void document.fonts.ready.then(() => {
  window.heroReady = true;
});
