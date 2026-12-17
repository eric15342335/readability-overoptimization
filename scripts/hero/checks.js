// Layout checks on the rendered hero, run by scripts/docs_hero.py through page.evaluate.
// Returns a list of failures (empty when the layout is clean). Page conventions:
//   #hero               the canvas; every text stays inside it
//   [data-panel]        a panel; its texts stay inside it
//   [data-one-line]     text that must fit on one line
//   [data-mark]         a chart mark: contrast >= 3:1 against the surface under it
//   [data-on="<color>"] the surface under a text or mark, when it is not a CSS background
() => {
  const failures = [];
  const hero = document.querySelector("#hero");
  if (!hero) return ["no #hero element"];

  // Any CSS colour (hex, rgb, oklch, ...) to [r, g, b, a] through a 1x1 canvas.
  const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const rgba = (css) => {
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = "#000";
    ctx.fillStyle = css;
    ctx.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
    return [r, g, b, a / 255];
  };
  const over = (top, bottom) =>
    top.slice(0, 3).map((c, i) => c * top[3] + bottom[i] * (1 - top[3]));
  const lum = (rgb) =>
    rgb
      .map((c) => c / 255)
      .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
      .reduce((s, c, i) => s + c * [0.2126, 0.7152, 0.0722][i], 0);
  const contrast = (a, b) => {
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
  };
  // The opaque colour under element `el`: the nearest data-on, else composited backgrounds.
  const surface = (el) => {
    const layers = [];
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const on = n.getAttribute("data-on");
      if (on) {
        layers.push([...rgba(on).slice(0, 3), 1]);
        break;
      }
      const bg = rgba(getComputedStyle(n).backgroundColor);
      if (bg[3] > 0) layers.push(bg);
      if (bg[3] === 1) break;
    }
    return layers.reduceRight((acc, layer) => over(layer, acc), [255, 255, 255]);
  };
  const name = (el) => `"${(el.textContent || "").trim().slice(0, 40)}"`;
  const inside = (r, box) =>
    r.left >= box.left - 0.5 &&
    r.right <= box.right + 0.5 &&
    r.top >= box.top - 0.5 &&
    r.bottom <= box.bottom + 0.5;

  // Every visible text node, with its line boxes.
  const texts = [];
  const walker = document.createTreeWalker(hero, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (!node.textContent.trim()) continue;
    const el = node.parentElement;
    const range = document.createRange();
    range.selectNodeContents(node);
    const rects = [...range.getClientRects()].filter((r) => r.width > 0 && r.height > 0);
    if (rects.length) texts.push({ el, rects });
  }
  if (!texts.length) failures.push("no text found");

  // The README shows the 1.5x PNG at 900 px, so 1 css px is 0.75 display px. Text of at least
  // 11 display px (22 PNG px) needs 22 / 1.5 css px.
  const floor = 22 / 1.5;
  const sizes = new Set();
  for (const { el, rects } of texts) {
    const style = getComputedStyle(el);
    const size = parseFloat(style.fontSize);
    sizes.add(size);
    if (size < floor) failures.push(`${name(el)} is ${size}px, under ${floor.toFixed(2)}px`);
    if (!/Geist/.test(style.fontFamily)) failures.push(`${name(el)} is not set in Geist`);
    const isSvg = el instanceof SVGElement;
    const ink = rgba(isSvg ? style.fill : style.color);
    const bg = surface(el);
    const ratio = contrast(over(ink, bg), bg);
    if (ratio < 4.5) failures.push(`${name(el)} contrast ${ratio.toFixed(2)}:1, under 4.5:1`);
    const box = (el.closest("[data-panel]") || hero).getBoundingClientRect();
    for (const r of rects) {
      if (!inside(r, box)) failures.push(`${name(el)} leaves its panel or the canvas`);
    }
  }
  if (sizes.size > 5) failures.push(`${sizes.size} font sizes, over 5: ${[...sizes].join(", ")}`);

  // No two text nodes overlap (1 px tolerance for touching line boxes).
  for (let i = 0; i < texts.length; i++) {
    for (let j = i + 1; j < texts.length; j++) {
      for (const a of texts[i].rects) {
        for (const b of texts[j].rects) {
          const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
          const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
          if (w > 1 && h > 1) failures.push(`${name(texts[i].el)} overlaps ${name(texts[j].el)}`);
        }
      }
    }
  }

  for (const el of hero.querySelectorAll("[data-one-line]")) {
    const range = document.createRange();
    range.selectNodeContents(el);
    const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top)));
    if (lines.size > 1) failures.push(`${name(el)} wraps onto ${lines.size} lines`);
  }

  for (const el of hero.querySelectorAll("[data-mark]")) {
    const style = getComputedStyle(el);
    const paint = el.tagName === "line" || style.fill === "none" ? style.stroke : style.fill;
    const bg = surface(el);
    const ratio = contrast(over(rgba(paint), bg), bg);
    if (ratio < 3)
      failures.push(
        `mark ${el.getAttribute("data-mark")} contrast ${ratio.toFixed(2)}:1, under 3:1`,
      );
  }

  // Every element stays inside the canvas (catches overflowing boxes and SVG marks).
  const canvas = hero.getBoundingClientRect();
  for (const el of hero.querySelectorAll("*")) {
    const r = el.getBoundingClientRect();
    if (r.width && r.height && !inside(r, canvas))
      failures.push(`<${el.tagName}> leaves the canvas`);
  }

  const geist = [...document.fonts].filter((f) => f.family.replace(/"/g, "") === "Geist");
  if (!geist.some((f) => f.status === "loaded")) failures.push("Geist never loaded");
  for (const { el } of texts) {
    const s = getComputedStyle(el);
    if (!document.fonts.check(`${s.fontWeight} ${s.fontSize} Geist`)) {
      failures.push(`Geist ${s.fontWeight} not ready for ${name(el)}`);
    }
  }
  return [...new Set(failures)];
};
