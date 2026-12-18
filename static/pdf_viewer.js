// PDF reader built on PDF.js. Pages are laid out in one scrolling column.
// Canvases are rendered only for pages near the viewport; text layers are
// built for every page in the background so the browser's Ctrl+F can find
// text anywhere in the document.

import * as pdfjsLib from "/static/pdfjs/pdf.min.mjs";

pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/pdfjs/pdf.worker.min.mjs";

const PDF_PATH = document.body.dataset.path;
const STORAGE_KEY = "pdfview:" + PDF_PATH;
const CSS_UNITS = 96 / 72;          // PDF points -> CSS px at 100% zoom
const PAGE_GAP = 12;                // must match #viewer gap in the CSS
const MAX_CANVAS_PIXELS = 16e6;     // cap on one canvas's backing store
const ZOOM_STEPS = [0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4];

const viewer = document.getElementById("viewer");
const pageInput = document.getElementById("page-input");
const pageCount = document.getElementById("page-count");
const zoomLabel = document.getElementById("zoom-label");
const fitWidthBtn = document.getElementById("fit-width");
const fitPageBtn = document.getElementById("fit-page");
const darkBtn = document.getElementById("dark");

let pdf = null;
let pages = [];          // {div, canvas, width, height, renderedScale, task, visible}
let zoomMode = "width";  // "width", "page", or a number (1 = 100%)
let scale = 1;           // CSS px per PDF point

// ---------------------------------------------------------------------------
// Saved state (per file, in localStorage)
// ---------------------------------------------------------------------------

function loadState() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {};
  } catch {
    return {};
  }
}

function saveState() {
  const pos = currentPosition();
  localStorage.setItem(STORAGE_KEY, JSON.stringify({
    page: pos.page,
    offset: pos.offset,
    zoom: zoomMode,
    dark: document.body.classList.contains("dark"),
  }));
}

// ---------------------------------------------------------------------------
// Scroll position: which page is at the top of the window, and how far into it
// ---------------------------------------------------------------------------

function toolbarHeight() {
  return document.getElementById("toolbar").offsetHeight;
}

function currentPosition() {
  const top = window.scrollY + toolbarHeight();
  for (let i = 0; i < pages.length; i++) {
    const div = pages[i].div;
    if (div.offsetTop + div.offsetHeight > top) {
      const offset = (top - div.offsetTop) / div.offsetHeight;
      return { page: i + 1, offset: Math.max(0, offset) };
    }
  }
  return { page: pages.length, offset: 0 };
}

function scrollToPosition(page, offset = 0) {
  const div = pages[Math.min(Math.max(page, 1), pages.length) - 1].div;
  window.scrollTo(0, div.offsetTop + offset * div.offsetHeight - toolbarHeight() - 4);
}

// ---------------------------------------------------------------------------
// Zoom
// ---------------------------------------------------------------------------

function computeScale(mode) {
  if (typeof mode === "number") return mode * CSS_UNITS;
  // Fit modes use the first page as the reference size.
  const p = pages[0];
  const availW = document.documentElement.clientWidth - 32;
  const availH = window.innerHeight - toolbarHeight() - 2 * PAGE_GAP;
  const fitW = availW / p.width;
  return mode === "width" ? fitW : Math.min(fitW, availH / p.height);
}

function setZoom(mode) {
  const pos = pages.length ? currentPosition() : null;
  zoomMode = mode;
  scale = computeScale(mode);
  viewer.style.setProperty("--total-scale-factor", scale);
  zoomLabel.textContent = Math.round((scale / CSS_UNITS) * 100) + "%";
  fitWidthBtn.classList.toggle("active", mode === "width");
  fitPageBtn.classList.toggle("active", mode === "page");
  if (pos) scrollToPosition(pos.page, pos.offset);
  // Existing canvases are stretched by CSS until re-rendered at the new scale.
  scheduleRender();
  saveState();
}

function stepZoom(direction) {
  const current = scale / CSS_UNITS;
  const next = direction > 0
    ? ZOOM_STEPS.find((z) => z > current + 0.01)
    : [...ZOOM_STEPS].reverse().find((z) => z < current - 0.01);
  if (next !== undefined) setZoom(next);
}

// ---------------------------------------------------------------------------
// Page layout and rendering
// ---------------------------------------------------------------------------

function setPageSize(p, width, height) {
  p.width = width;
  p.height = height;
  p.div.style.setProperty("--page-w", width);
  p.div.style.setProperty("--page-h", height);
}

function buildPages(firstPageViewport) {
  for (let i = 0; i < pdf.numPages; i++) {
    const div = document.createElement("div");
    div.className = "page";
    div.dataset.index = i;
    viewer.appendChild(div);
    const p = { div, canvas: null, renderedScale: 0, task: null, visible: false };
    // Until a page is loaded, assume it is the same size as page 1.
    setPageSize(p, firstPageViewport.width, firstPageViewport.height);
    pages.push(p);
  }
}

const observer = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    pages[entry.target.dataset.index].visible = entry.isIntersecting;
  }
  scheduleRender();
}, { rootMargin: "100% 0px" });  // start rendering one screen ahead

let renderTimer = null;
function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(renderVisible, 50);
}

function renderVisible() {
  for (const p of pages) {
    if (p.visible) {
      if (p.renderedScale !== scale) renderPage(p);
    } else if (p.canvas) {
      // Free canvases far from view to keep memory bounded on long documents.
      p.task?.cancel();
      p.canvas.remove();
      p.canvas = null;
      p.renderedScale = 0;
    }
  }
}

async function renderPage(p) {
  const targetScale = scale;
  p.task?.cancel();
  const page = await pdf.getPage(Number(p.div.dataset.index) + 1);
  const viewport = page.getViewport({ scale: targetScale });
  let pixelRatio = window.devicePixelRatio || 1;
  const pixels = viewport.width * viewport.height * pixelRatio ** 2;
  if (pixels > MAX_CANVAS_PIXELS) pixelRatio *= Math.sqrt(MAX_CANVAS_PIXELS / pixels);

  // Draw into a fresh canvas and swap it in when done, so the old (stretched)
  // canvas stays on screen instead of flashing white during a zoom.
  const canvas = document.createElement("canvas");
  canvas.width = Math.floor(viewport.width * pixelRatio);
  canvas.height = Math.floor(viewport.height * pixelRatio);
  const task = page.render({
    canvas,
    viewport,
    transform: pixelRatio !== 1 ? [pixelRatio, 0, 0, pixelRatio, 0, 0] : null,
  });
  p.task = task;
  try {
    await task.promise;
  } catch (err) {
    if (!(err instanceof pdfjsLib.RenderingCancelledException)) console.error(err);
    return;
  }
  if (p.task !== task) return;
  p.task = null;
  if (p.canvas) p.canvas.replaceWith(canvas);
  else p.div.prepend(canvas);
  p.canvas = canvas;
  p.renderedScale = targetScale;
}

// Text layers are sized with the --total-scale-factor CSS variable, so they
// follow zoom changes without being rebuilt.
async function buildTextLayers() {
  for (let i = 0; i < pages.length; i++) {
    const p = pages[i];
    const page = await pdf.getPage(i + 1);
    const viewport = page.getViewport({ scale: 1 });
    if (viewport.width !== p.width || viewport.height !== p.height) {
      setPageSize(p, viewport.width, viewport.height);
    }
    const container = document.createElement("div");
    container.className = "textLayer";
    p.div.appendChild(container);
    const textLayer = new pdfjsLib.TextLayer({
      textContentSource: page.streamTextContent(),
      container,
      viewport,
    });
    await textLayer.render();
    const end = document.createElement("div");
    end.className = "endOfContent";
    container.appendChild(end);
    // Let the page stay responsive while working through long documents.
    if (i % 5 === 4) await new Promise((r) => setTimeout(r, 0));
  }
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function updatePageInput() {
  if (document.activeElement !== pageInput) {
    pageInput.value = currentPosition().page;
  }
}

let saveTimer = null;
window.addEventListener("scroll", () => {
  updatePageInput();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveState, 300);
});

window.addEventListener("resize", () => {
  if (typeof zoomMode === "string") setZoom(zoomMode);
});

pageInput.addEventListener("change", () => {
  scrollToPosition(parseInt(pageInput.value, 10) || 1);
  pageInput.blur();
});

document.getElementById("zoom-in").onclick = () => stepZoom(1);
document.getElementById("zoom-out").onclick = () => stepZoom(-1);
fitWidthBtn.onclick = () => setZoom("width");
fitPageBtn.onclick = () => setZoom("page");

function toggleDark() {
  document.body.classList.toggle("dark");
  darkBtn.classList.toggle("active", document.body.classList.contains("dark"));
  saveState();
}
darkBtn.onclick = toggleDark;

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target === pageInput) return;
  const actions = {
    "+": () => stepZoom(1),
    "=": () => stepZoom(1),
    "-": () => stepZoom(-1),
    "w": () => setZoom("width"),
    "f": () => setZoom("page"),
    "d": toggleDark,
    "g": () => pageInput.select(),
  };
  if (actions[e.key]) {
    e.preventDefault();
    actions[e.key]();
  }
});

// Mark the text layer being selected in, so .endOfContent can extend over the
// page and keep the selection from jumping when the mouse leaves the text.
document.addEventListener("pointerdown", (e) => {
  e.target.closest?.(".textLayer")?.classList.add("selecting");
});
document.addEventListener("pointerup", () => {
  for (const el of document.querySelectorAll(".textLayer.selecting")) {
    el.classList.remove("selecting");
  }
});

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

async function main() {
  pdf = await pdfjsLib.getDocument({
    url: "/raw?path=" + encodeURIComponent(PDF_PATH),
    cMapUrl: "/static/pdfjs/cmaps/",
    standardFontDataUrl: "/static/pdfjs/standard_fonts/",
    wasmUrl: "/static/pdfjs/wasm/",
  }).promise;

  const first = await pdf.getPage(1);
  buildPages(first.getViewport({ scale: 1 }));
  pageCount.textContent = "/ " + pdf.numPages;

  const state = loadState();
  // A #page=N in the URL overrides the saved position.
  const hashPage = parseInt(new URLSearchParams(location.hash.slice(1)).get("page"), 10);
  if (state.dark) toggleDark();
  setZoom(state.zoom ?? "width");
  if (hashPage) scrollToPosition(hashPage);
  else if (state.page) scrollToPosition(state.page, state.offset);
  updatePageInput();

  for (const p of pages) observer.observe(p.div);
  buildTextLayers();
}

main().catch((err) => {
  console.error(err);
  viewer.innerHTML = "";
  const msg = document.createElement("div");
  msg.id = "error";
  msg.textContent = "Could not open PDF: " + err.message;
  viewer.appendChild(msg);
});
