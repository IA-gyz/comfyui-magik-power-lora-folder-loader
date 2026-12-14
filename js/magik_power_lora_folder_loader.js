// Magik Power Lora Folder Loader -- frontend extension.
//
// Pairs with magik_power_lora_folder_loader.py. When the "lora_folder" combo or the
// "include_subfolders" toggle changes (or on node creation / workflow load / manual rescan),
// this fetches the loras in that folder from the backend and atomically replaces the row
// state -- there is exactly one rows widget, so switching folders can never leave stale rows
// from a previous folder behind.
//
// Row state lives in a single custom widget ("lora_rows") whose value is
// { rows: [...], _version: 1 } with one { on, lora, strength } entry per lora file. That
// value is what gets serialized into widgets_values. Because ComfyUI's prompt builder maps
// widget *names* to input names, a single "lora_rows" widget would never reach Python as the
// "lora_1..N" dicts execute() expects -- so this file also installs a graphToPrompt patch
// (expandLoraRowsIntoPrompt) that copies each row into the node's prompt inputs as
// lora_1, lora_2, ... immediately before the prompt is sent to the backend.
//
// Each row has an info button (a small "i" circle left of the strength stepper). It is filled
// green when the lora's sidecar already has trigger words, dim outline otherwise. Clicking it
// opens a dialog to fetch trigger words / base model / link from Civitai (by file hash, via
// the backend), copy them, or clear them. The badge map lives in rowsWidget._hasWords -- it is
// never part of widget.value, so it isn't serialized or sent to Python.
//
// Strength interaction per row: click the left/right arrows to step +/-0.05, click-and-drag
// the value to scrub it, or click without dragging to type an exact number.
//
// widget.mouse() checks event.type for "down"/"move"/"up" suffixes so it works whether the
// LiteGraph build fires "pointerdown" or "mousedown" style events; drag deltas use
// event.deltaX when present and fall back to a manual delta otherwise.

import { app } from "../../scripts/app.js";

const NODE_TYPE = "Magik.PowerLoraFolderLoader";
const LIST_LORAS_ROUTE = "/magik/power_lora_folder_loader/loras";
const INFO_ROUTE = "/magik/power_lora_folder_loader/info";
const ROW_HEIGHT = 22;
const STRENGTH_STEP = 0.05;
const STRENGTH_DRAG_SCALE = 0.05;
const ROWS_WIDGET_TYPE = "MAGIK_LORA_ROWS";
const ROWS_WIDGET_VERSION = 1;
const REFRESH_DEBOUNCE_MS = 50;

async function fetchLorasForFolder(folder, recursive) {
  try {
    const url =
      `${LIST_LORAS_ROUTE}?folder=${encodeURIComponent(folder)}` +
      `&recursive=${recursive ? "true" : "false"}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    return { loras: data.loras || [], hasWords: data.hasWords || {} };
  } catch (err) {
    console.warn(`[${NODE_TYPE}] Failed to fetch loras for folder "${folder}":`, err);
    return null; // caller keeps existing rows (or falls back to the saved workflow state)
  }
}

// ---------------------------------------------------------------------------------------
// Widget lookup helpers
// ---------------------------------------------------------------------------------------

function getRowsWidget(node) {
  return node.widgets?.find((w) => w.type === ROWS_WIDGET_TYPE);
}

function getFolderWidget(node) {
  return node.widgets?.find((w) => w.name === "lora_folder");
}

function getRecursiveWidget(node) {
  return node.widgets?.find((w) => w.name === "include_subfolders");
}

// Saved row state comes from widgets_values: the current format is a single
// { rows: [...], _version: 1 } entry (the rows widget's value); older workflows stored one
// { on, lora, strength } entry per row, which we still accept.
function savedRowsFromWidgetsValues(widgetsValues) {
  if (!Array.isArray(widgetsValues)) return [];
  for (const v of widgetsValues) {
    if (v && Array.isArray(v.rows)) {
      return v.rows.filter((r) => r && typeof r.lora === "string");
    }
  }
  return widgetsValues.filter((v) => v && typeof v === "object" && typeof v.lora === "string");
}

// Per-node debounce so callback + onWidgetChanged (both fired by some LiteGraph builds) don't
// trigger two round-trips for one user click.
function scheduleRefresh(node) {
  if (node._magikRefreshTimer) clearTimeout(node._magikRefreshTimer);
  node._magikRefreshTimer = setTimeout(() => {
    node._magikRefreshTimer = null;
    refreshLoraRows(node);
  }, REFRESH_DEBOUNCE_MS);
}

// ---------------------------------------------------------------------------------------
// {rows: [...]} -> lora_1..N expansion for the prompt sent to the backend.
// ---------------------------------------------------------------------------------------

let _graphToPromptPatched = false;

function patchGraphToPromptForLoraRows() {
  if (_graphToPromptPatched) return;
  if (typeof app.graphToPrompt !== "function") return;
  _graphToPromptPatched = true;
  const original = app.graphToPrompt;
  app.graphToPrompt = async function (...args) {
    const result = await original.apply(this, args);
    try {
      expandLoraRowsIntoPrompt(result);
    } catch (err) {
      console.warn(`[${NODE_TYPE}] Failed to expand lora rows into prompt:`, err);
    }
    return result;
  };
}

function expandLoraRowsIntoPrompt(result) {
  if (!result || !result.output) return;
  const nodes = app.graph?._nodes || [];
  const nodesById = {};
  for (const n of nodes) nodesById[n.id] = n;

  for (const nodeIdStr of Object.keys(result.output)) {
    const node = nodesById[parseInt(nodeIdStr, 10)];
    if (!node || node.type !== NODE_TYPE) continue;
    const rowsWidget = getRowsWidget(node);
    if (!rowsWidget) continue;

    const nodeOutput = result.output[nodeIdStr];
    const inputs = nodeOutput.inputs || (nodeOutput.inputs = {});
    // Strip any previous expansion plus the raw "lora_rows" widget value so stale rows can
    // never linger in the prompt. Match ONLY the row keys (lora_rows / lora_<digits>): the
    // required "lora_folder" widget input also starts with "lora_", and deleting it makes
    // the backend reject the prompt ("Required input is missing: lora_folder").
    for (const k of Object.keys(inputs)) {
      if (k === "lora_rows" || /^lora_\d+$/.test(k)) delete inputs[k];
    }
    const rows = rowsWidget.value?.rows || [];
    rows.forEach((row, i) => {
      if (!row || typeof row.lora !== "string") return;
      inputs[`lora_${i + 1}`] = {
        on: !!row.on,
        lora: row.lora,
        strength: Number(row.strength) || 0,
      };
    });
  }
}

// ---------------------------------------------------------------------------------------
// Info dialog: trigger words / base model / Civitai link for one lora, with Fetch + Clear.
// Everything that came from Civitai is written with textContent (never innerHTML), and the
// link is only used if it points at civitai.red or civitai.com.
// ---------------------------------------------------------------------------------------

function el(tag, style, text) {
  const e = document.createElement(tag);
  if (style) Object.assign(e.style, style);
  if (text !== undefined) e.textContent = text;
  return e;
}

function styledButton(label) {
  const b = el(
    "button",
    {
      background: "#333",
      color: "#ddd",
      border: "1px solid #666",
      borderRadius: "4px",
      padding: "4px 10px",
      cursor: "pointer",
      font: "12px Arial, sans-serif",
    },
    label
  );
  b.type = "button";
  return b;
}

async function getLoraInfo(lora) {
  try {
    const resp = await fetch(`${INFO_ROUTE}?lora=${encodeURIComponent(lora)}`);
    return (await resp.json().catch(() => null)) || { status: "error", message: `HTTP ${resp.status}` };
  } catch (err) {
    return { status: "error", message: String(err) };
  }
}

async function postLoraInfo(action, lora) {
  try {
    const resp = await fetch(`${INFO_ROUTE}/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lora }),
    });
    return (await resp.json().catch(() => null)) || { status: "error", message: `HTTP ${resp.status}` };
  } catch (err) {
    return { status: "error", message: String(err) };
  }
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (err) {
    // fall through to the legacy path (the async clipboard API needs a secure context)
  }
  const ta = el("textarea", { position: "fixed", opacity: "0" });
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (err) {
    ok = false;
  }
  ta.remove();
  return ok;
}

let activeInfoDialog = null;

function closeInfoDialog() {
  if (!activeInfoDialog) return;
  activeInfoDialog.close();
  activeInfoDialog = null;
}

function openInfoDialog(node, rowsWidget, lora) {
  closeInfoDialog();

  const overlay = el("div", {
    position: "fixed",
    inset: "0",
    background: "rgba(0,0,0,0.55)",
    zIndex: "10000",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
  });
  const panel = el("div", {
    background: "#222",
    color: "#ddd",
    border: "1px solid #555",
    borderRadius: "8px",
    padding: "16px",
    width: "min(520px, 92vw)",
    maxHeight: "80vh",
    overflowY: "auto",
    font: "13px Arial, sans-serif",
    boxShadow: "0 8px 32px rgba(0,0,0,0.6)",
  });
  overlay.appendChild(panel);

  panel.appendChild(el("div", { fontSize: "15px", fontWeight: "bold", wordBreak: "break-all" }, lora.split("/").pop()));
  panel.appendChild(el("div", { color: "#888", fontSize: "11px", marginBottom: "10px", wordBreak: "break-all" }, lora));

  const meta = el("div", { marginBottom: "10px", lineHeight: "1.6" });
  const wordsHeader = el("div", {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "6px",
  });
  wordsHeader.appendChild(el("span", { fontWeight: "bold" }, "Trigger words"));
  const copyAllBtn = styledButton("Copy all");
  wordsHeader.appendChild(copyAllBtn);
  const chips = el("div", { display: "flex", flexWrap: "wrap", gap: "6px", marginBottom: "10px" });
  const status = el("div", { minHeight: "18px", color: "#aaa", fontSize: "12px", marginBottom: "10px" });
  const buttons = el("div", { display: "flex", gap: "8px", justifyContent: "flex-end" });
  const fetchBtn = styledButton("Fetch from Civitai");
  const clearBtn = styledButton("Clear");
  const closeBtn = styledButton("Close");
  buttons.append(fetchBtn, clearBtn, closeBtn);
  panel.append(meta, wordsHeader, chips, status, buttons);

  let currentWords = [];
  let hasData = false;

  const setStatus = (msg, isError = false) => {
    status.textContent = msg;
    status.style.color = isError ? "#e08080" : "#aaa";
  };
  const setBusy = (busy) => {
    fetchBtn.disabled = busy;
    fetchBtn.textContent = busy ? "Working\u2026" : "Fetch from Civitai";
    clearBtn.disabled = busy || !hasData;
  };

  function render(info) {
    currentWords = info?.trainedWords || [];
    const civ = info?.civitai;
    hasData = !!civ || currentWords.length > 0;

    meta.textContent = "";
    const addLine = (label, value) => {
      if (!value) return;
      const line = el("div");
      line.appendChild(el("span", { color: "#888" }, `${label}: `));
      line.appendChild(el("span", null, String(value)));
      meta.appendChild(line);
    };
    if (civ) {
      addLine("Model", civ.name);
      addLine("Version", civ.versionName);
      addLine("Base model", civ.baseModel);
      if (typeof civ.link === "string" && /^https:\/\/civitai\.(red|com)\//.test(civ.link)) {
        const line = el("div");
        const a = el("a", { color: "#8fce00" }, "Open on Civitai");
        a.href = civ.link;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        line.appendChild(a);
        meta.appendChild(line);
      }
    } else {
      meta.appendChild(el("div", { color: "#888" }, "No Civitai info saved for this lora yet."));
    }

    chips.textContent = "";
    if (!currentWords.length) chips.appendChild(el("div", { color: "#888" }, "No trigger words saved."));
    for (const word of currentWords) {
      const chip = el(
        "span",
        {
          background: "#333",
          border: "1px solid #666",
          borderRadius: "10px",
          padding: "2px 9px",
          cursor: "pointer",
        },
        word
      );
      chip.title = "Click to copy";
      chip.addEventListener("click", async () => {
        setStatus((await copyText(word)) ? `Copied "${word}"` : "Copy failed", false);
      });
      chips.appendChild(chip);
    }

    copyAllBtn.disabled = !currentWords.length;
    clearBtn.disabled = !hasData;
    if (info) {
      // keep the row's badge in sync with what's actually saved on disk
      rowsWidget._hasWords = { ...(rowsWidget._hasWords || {}), [lora]: currentWords.length > 0 };
      node.setDirtyCanvas(true, true);
    }
  }

  copyAllBtn.addEventListener("click", async () => {
    setStatus((await copyText(currentWords.join(", "))) ? "Copied all trigger words." : "Copy failed", false);
  });

  fetchBtn.addEventListener("click", async () => {
    setBusy(true);
    setStatus("Hashing the file and contacting Civitai (large files can take a few seconds)\u2026");
    const result = await postLoraInfo("fetch", lora);
    setBusy(false);
    if (result.status === "ok") {
      render(result);
      setStatus(
        currentWords.length
          ? `Saved ${currentWords.length} trigger word(s).`
          : "Found on Civitai, but it lists no trigger words."
      );
    } else {
      setStatus(result.message || "Fetch failed.", result.status !== "not_found");
    }
  });

  clearBtn.addEventListener("click", async () => {
    if (!window.confirm(`Remove the saved Civitai info for ${lora.split("/").pop()}?`)) return;
    setBusy(true);
    setStatus("Clearing\u2026");
    const result = await postLoraInfo("clear", lora);
    setBusy(false);
    if (result.status === "ok") {
      render(result);
      setStatus("Cleared.");
    } else {
      setStatus(result.message || "Clear failed.", true);
    }
  });

  const onKey = (e) => {
    if (e.key === "Escape") closeInfoDialog();
  };
  document.addEventListener("keydown", onKey);
  overlay.addEventListener("mousedown", (e) => {
    if (e.target === overlay) closeInfoDialog();
  });
  closeBtn.addEventListener("click", closeInfoDialog);
  activeInfoDialog = {
    close() {
      document.removeEventListener("keydown", onKey);
      overlay.remove();
    },
  };
  document.body.appendChild(overlay);

  render(null);
  setStatus("Loading\u2026");
  getLoraInfo(lora).then((result) => {
    if (result.status === "ok") {
      render(result);
      setStatus("");
    } else {
      setStatus(result.message || "Could not load info.", true);
    }
  });
}

// ---------------------------------------------------------------------------------------
// Rows widget: one custom widget that owns the whole { rows: [...] } state, draws every row,
// and hit-tests mouse events itself.
// ---------------------------------------------------------------------------------------

function drawArrow(ctx, cx, cy, size, direction) {
  // direction: -1 points left, 1 points right
  ctx.beginPath();
  ctx.moveTo(cx - (direction * size) / 2, cy - size / 2);
  ctx.lineTo(cx - (direction * size) / 2, cy + size / 2);
  ctx.lineTo(cx + (direction * size) / 2, cy);
  ctx.closePath();
  ctx.fill();
}

function makeRowsWidget(node) {
  const widget = {
    name: "lora_rows",
    type: ROWS_WIDGET_TYPE,
    value: { rows: [], _version: ROWS_WIDGET_VERSION }, // serialized; expanded to lora_x on prompt
    _hasWords: {}, // badge state only -- never serialized
    _hits: [], // per-row hit rects, rebuilt on every draw
    _widgetY: 0,
    _dragRow: null,
    _movedWhileDragging: false,
    _lastDragX: 0,
    serializeValue() {
      return this.value;
    },
    computeSize(width) {
      const rows = (this.value && this.value.rows) || [];
      // Minimum one row so an empty folder still renders (and shows the placeholder line)
      // instead of collapsing to a zero-height widget.
      return [width, Math.max(rows.length, 1) * ROW_HEIGHT];
    },
    draw(ctx, drawNode, widgetWidth, y, widgetHeight) {
      const rows = this.value.rows || [];
      const H = ROW_HEIGHT;
      const margin = 8;
      const boxSize = 14;
      const arrowZone = 16;
      const valueZone = 44;
      const strengthAreaWidth = arrowZone * 2 + valueZone;
      const infoZone = 20;

      this._widgetY = y;
      this._hits = [];

      ctx.save();

      if (rows.length === 0) {
        ctx.font = "12px Arial";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#888888";
        ctx.fillText("No LoRAs in this folder.", margin, y + H / 2);
        ctx.restore();
        return;
      }

      rows.forEach((row, i) => {
        const rowY = y + i * H;
        const midY = rowY + H / 2;

        ctx.fillStyle = "rgba(255,255,255,0.04)";
        ctx.fillRect(margin, rowY + 1, widgetWidth - margin * 2, H - 3);

        // on/off checkbox
        const boxX = margin + 4;
        const boxY = rowY + (H - boxSize) / 2;
        ctx.strokeStyle = "#999";
        ctx.lineWidth = 1;
        ctx.strokeRect(boxX, boxY, boxSize, boxSize);
        if (row.on) {
          ctx.fillStyle = "#8fce00";
          ctx.fillRect(boxX + 2, boxY + 2, boxSize - 4, boxSize - 4);
        }

        // filename label (ellipsized to fit)
        const labelX = boxX + boxSize + 8;
        const labelMaxWidth = widgetWidth - margin * 2 - boxSize - strengthAreaWidth - infoZone - 20;
        ctx.font = "12px Arial";
        ctx.textBaseline = "middle";
        ctx.fillStyle = row.on ? "#dddddd" : "#777777";
        const fullLabel = (row.lora || "").split("/").pop() || "";
        let label = fullLabel;
        while (label.length > 4 && ctx.measureText(label).width > labelMaxWidth) {
          label = label.slice(0, -2);
        }
        if (label !== fullLabel) label += "\u2026";
        ctx.fillText(label, labelX, midY);

        // info button: filled green when this lora already has trigger words saved, dim
        // outline otherwise. Clicking it opens the info dialog.
        const infoCX = widgetWidth - margin - strengthAreaWidth - infoZone / 2;
        ctx.beginPath();
        ctx.arc(infoCX, midY, 7, 0, Math.PI * 2);
        if (this._hasWords && this._hasWords[row.lora]) {
          ctx.fillStyle = "#8fce00";
          ctx.fill();
        } else {
          ctx.strokeStyle = "#777777";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        ctx.fillStyle = this._hasWords && this._hasWords[row.lora] ? "#1a1a1a" : "#999999";
        ctx.font = "bold 11px Arial";
        ctx.textAlign = "center";
        ctx.fillText("i", infoCX, midY + 0.5);
        ctx.textAlign = "left";
        ctx.font = "12px Arial";

        // strength stepper: [ < ] [ value ] [ > ]
        const strengthX = widgetWidth - margin - strengthAreaWidth;
        const strengthY = rowY + 2;
        const strengthH = H - 5;

        ctx.fillStyle = "rgba(0,0,0,0.3)";
        ctx.fillRect(strengthX, strengthY, strengthAreaWidth, strengthH);
        ctx.strokeStyle = "#555";
        ctx.strokeRect(strengthX, strengthY, strengthAreaWidth, strengthH);

        ctx.fillStyle = row.on ? "#bbbbbb" : "#666666";
        drawArrow(ctx, strengthX + arrowZone / 2, midY, 8, -1);
        drawArrow(ctx, strengthX + arrowZone + valueZone + arrowZone / 2, midY, 8, 1);

        ctx.fillStyle = row.on ? "#ffffff" : "#777777";
        ctx.textAlign = "center";
        ctx.fillText(Number(row.strength).toFixed(2), strengthX + arrowZone + valueZone / 2, midY);
        ctx.textAlign = "left";

        this._hits.push({
          box: { x: boxX, y: boxY, w: boxSize, h: boxSize },
          info: { x: infoCX - 8, y: rowY + 2, w: 16, h: H - 5 },
          dec: { x: strengthX, y: strengthY, w: arrowZone, h: strengthH },
          val: { x: strengthX + arrowZone, y: strengthY, w: valueZone, h: strengthH },
          inc: { x: strengthX + arrowZone + valueZone, y: strengthY, w: arrowZone, h: strengthH },
        });
      });

      ctx.restore();
    },
    mouse(event, pos, mouseNode) {
      const [x, y] = pos;
      const type = event.type || "";
      const dragging = this._dragRow !== null && this._dragRow !== undefined;

      // Ongoing drag (or its release) is handled first, regardless of which row the cursor is
      // over, so scrubbing doesn't silently stop when the pointer crosses a row boundary and
      // a release outside the original row still ends the drag cleanly.
      if (type.endsWith("move") && dragging) {
        const dragRow = (this.value.rows || [])[this._dragRow];
        if (dragRow) {
          const dx = typeof event.deltaX === "number" ? event.deltaX : x - this._lastDragX;
          this._lastDragX = x;
          if (dx) {
            this._movedWhileDragging = true;
            dragRow.strength = Math.round((dragRow.strength + dx * STRENGTH_DRAG_SCALE) * 100) / 100;
            mouseNode.setDirtyCanvas(true, true);
          }
        }
        return true;
      }
      if (type.endsWith("up") && dragging) {
        const dragRow = (this.value.rows || [])[this._dragRow];
        this._dragRow = null;
        if (!this._movedWhileDragging && dragRow) {
          // A plain click (no drag) on the value -- prompt for an exact number.
          const entered = window.prompt("Strength", dragRow.strength);
          const parsed = entered === null ? null : parseFloat(entered);
          if (parsed !== null && !Number.isNaN(parsed)) {
            dragRow.strength = parsed;
            mouseNode.setDirtyCanvas(true, true);
          }
        }
        return true;
      }

      const rowIdx = Math.floor((y - (this._widgetY || 0)) / ROW_HEIGHT);
      const hits = this._hits[rowIdx];
      const row = (this.value.rows || [])[rowIdx];
      if (!hits || !row) return false;
      const within = (hit) =>
        hit && x >= hit.x && x <= hit.x + hit.w && y >= hit.y - 3 && y <= hit.y + hit.h + 3;

      if (type.endsWith("down")) {
        this._dragRow = null; // clear stale drag state from a missed "up" event
        if (within(hits.box)) {
          row.on = !row.on;
          mouseNode.setDirtyCanvas(true, true);
          return true;
        }
        if (within(hits.info)) {
          openInfoDialog(mouseNode, this, row.lora);
          return true;
        }
        if (within(hits.dec)) {
          row.strength = Math.round((row.strength - STRENGTH_STEP) * 100) / 100;
          mouseNode.setDirtyCanvas(true, true);
          return true;
        }
        if (within(hits.inc)) {
          row.strength = Math.round((row.strength + STRENGTH_STEP) * 100) / 100;
          mouseNode.setDirtyCanvas(true, true);
          return true;
        }
        if (within(hits.val)) {
          this._dragRow = rowIdx;
          this._movedWhileDragging = false;
          this._lastDragX = x;
          return true;
        }
      }
      return false;
    },
  };

  node.addCustomWidget(widget);
  return widget;
}

// ---------------------------------------------------------------------------------------
// Refresh: fetch the folder listing and atomically replace the rows state.
// ---------------------------------------------------------------------------------------

async function refreshLoraRows(node, explicitSavedRows) {
  const folderWidget = getFolderWidget(node);
  const rowsWidget = getRowsWidget(node);
  if (!rowsWidget) return;
  const folder = folderWidget ? folderWidget.value : ".";
  const recursive = !!getRecursiveWidget(node)?.value;
  // Guard against out-of-order responses: only the newest refresh may touch the rows.
  const token = (node._magikRefreshToken = (node._magikRefreshToken || 0) + 1);
  const fetched = await fetchLorasForFolder(folder, recursive);
  if (token !== node._magikRefreshToken) return;
  if (!fetched) {
    // Fetch failed. On initial load we still have the saved workflow rows in
    // explicitSavedRows -- apply them so a transient server error doesn't render an empty
    // node. A live folder switch keeps the current rows (and their on/strength state).
    if (explicitSavedRows && explicitSavedRows.length) {
      rowsWidget.value = {
        rows: explicitSavedRows.map((r) => ({ on: !!r.on, lora: r.lora, strength: r.strength })),
        _version: ROWS_WIDGET_VERSION,
      };
      node.setDirtyCanvas(true, true);
    }
    return;
  }

  // Preserve on/strength state, matched by lora path. On initial load this comes from the
  // saved workflow (explicitSavedRows); on a live folder switch or manual rescan it comes from
  // the rows currently in the widget.
  const priorSource = explicitSavedRows || rowsWidget.value.rows || [];
  const savedByName = {};
  for (const row of priorSource) {
    if (row && row.lora) savedByName[row.lora] = row;
  }

  // Atomic replace: the new state contains exactly the fetched loras -- rows from any
  // previously selected folder are gone by construction.
  rowsWidget.value = {
    rows: fetched.loras.map((loraPath) => {
      const prior = savedByName[loraPath];
      return {
        on: prior ? !!prior.on : true,
        lora: loraPath,
        strength: prior ? prior.strength : 1.0,
      };
    }),
    _version: ROWS_WIDGET_VERSION,
  };
  rowsWidget._hasWords = fetched.hasWords; // drives the info-button badges (not serialized)
  node.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "Magik.PowerLoraFolderLoader",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_TYPE) return;

    // Install the {rows} -> lora_x prompt-expansion hook once, before any node exists.
    patchGraphToPromptForLoraRows();

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);

      this.serialize_widgets = true;
      this._magikConfigured = false;

      this.addWidget("button", "\uD83D\uDD04 Rescan Folder", null, () => refreshLoraRows(this));
      makeRowsWidget(this);

      for (const name of ["lora_folder", "include_subfolders"]) {
        const w = this.widgets?.find((x) => x.name === name);
        if (w) {
          const origCallback = w.callback;
          w.callback = (...args) => {
            origCallback?.apply(w, args);
            scheduleRefresh(this);
          };
        }
      }

      // Defer: if this node is being created as part of a workflow load, onConfigure() fires
      // right after and calls refreshLoraRows() itself with the saved row state applied. If
      // not (a fresh node dragged from the menu), this fallback populates default rows.
      setTimeout(() => {
        if (!this._magikConfigured) refreshLoraRows(this);
      }, 32);

      return r;
    };

    // Some LiteGraph builds don't reliably fire the boolean/combo widget's callback, so also
    // listen to onWidgetChanged. scheduleRefresh debounces the two into a single round-trip.
    const onWidgetChanged = nodeType.prototype.onWidgetChanged;
    nodeType.prototype.onWidgetChanged = function (name, value, oldValue, widget) {
      const r = onWidgetChanged?.apply(this, arguments);
      if (name === "lora_folder" || name === "include_subfolders") {
        scheduleRefresh(this);
      }
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure?.apply(this, arguments);
      this._magikConfigured = true;
      refreshLoraRows(this, savedRowsFromWidgetsValues(info?.widgets_values));
      return r;
    };
  },
});