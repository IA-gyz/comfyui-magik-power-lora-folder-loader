# Magik Power Lora Folder Loader

Extract this folder into `ComfyUI/custom_nodes/`, restart ComfyUI, then refresh the browser.
Find the node under **Magik/Lora**.

**Magik Power Lora Folder Loader** (`Magik.PowerLoraFolderLoader`) is a
standalone port of rgthree-comfy's Power Lora Loader — no rgthree install
needed — that adds real folder behavior: pick a `lora_folder` and the node
auto-creates one on/off + strength row per LoRA file in that folder. Enabled
rows are applied in order with ComfyUI's standard `LoraLoader`.

- Inputs: `lora_folder` (combo of all subfolders found in the registered loras
  directories; `.` means LoRAs sitting directly in a loras base dir),
  `include_subfolders` (false — when true the listing recurses into
  sub-folders; with `.` it lists every LoRA), optional `model` and `clip`.
  Outputs: `MODEL`, `CLIP`.
- Per-row widgets: on/off checkbox, ellipsized filename, an "i" info button,
  and a strength stepper — click the ◀/▶ arrows to step ±0.05, drag the value
  to scrub, or click it without dragging to type an exact number. New rows
  start on with strength 1.0; on/off and strength are preserved per LoRA path
  across folder switches and rescans.
- A **🔄 Rescan Folder** button re-reads the current folder; changing the
  folder combo or subfolder toggle auto-refreshes it. Row state is stored in
  the workflow and expanded into `lora_1..N` prompt inputs at queue time, so
  switching folders never leaves stale rows behind.
- The info dialog can fetch LoRA info from Civitai by file SHA-256 and shows
  model/version/base model, an "Open on Civitai" link (points to civitai.red),
  and trigger words (click a chip to copy it, "Copy all" for the full list);
  "Clear" removes the saved info. Data is stored in a `<lora>.json` sidecar
  next to the LoRA file; the node owns only the
  `trainedWords`/`civitai`/`sha256` keys and leaves other keys in the file
  untouched. A green "i" badge means trigger words are already saved.
- A row is skipped (with a console warning) when off, when both strengths are
  0, or when its LoRA can't be resolved. LoRA names resolve leniently — exact,
  then case-insensitive, then filename-stem substring matching; several
  matches log a warning and use the first.
- Backend routes `GET /magik/power_lora_folder_loader/loras|info` and
  `POST .../info/fetch|.../info/clear` are registered once per server run, so
  restart (not just refresh) after editing the pack. File hashing is cached
  (LRU, 64 files); fetching requires internet access to civitai.com.

No extra Python dependencies.
