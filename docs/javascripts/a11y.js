// Two accessibility gaps in the markup that the theme's script adds, found by axe-core
// (scripts/docs_a11y.py). document$ emits on every page load, instant navigation included.

// A table or code block wider than its column scrolls sideways, so keyboard users must be able to
// focus it. The theme marks code blocks only when their box resizes, which misses blocks that grow
// wider once the web font loads, and never marks tables.
const scrollers = ".md-typeset__scrollwrap, .md-code__content";
const mark = (element) => {
  if (element.scrollWidth > element.clientWidth) element.setAttribute("tabindex", "0");
  else element.removeAttribute("tabindex");
};
const resized = new ResizeObserver((entries) => entries.forEach(({ target }) => mark(target)));

document$.subscribe(() => {
  // Each code block's copy button sits in an unnamed <nav>, so a page with several code blocks has
  // as many identical navigation landmarks. The button is not navigation: drop the landmark role.
  for (const bar of document.querySelectorAll(".md-code__nav")) bar.setAttribute("role", "none");
  resized.disconnect();
  document.querySelectorAll(scrollers).forEach((element) => resized.observe(element));
  document.fonts.ready.then(() => document.querySelectorAll(scrollers).forEach(mark));
});
