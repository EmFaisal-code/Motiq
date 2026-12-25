---
version: "1.0"
name: "Motiq Studio Design System"
product: "Motiq"
description: "Color-accurate dark broadcast studio interface for AI video frame interpolation and super-resolution, tuned for Anime and 3D Game workflows on Windows."
dial: "ENERGY 1 / RHYTHM 2 / MOTION 1"

colors:
  dark:
    canvas: "#111214"
    surface: "#17191C"
    surfaceElevated: "#1F2227"
    surfaceActive: "#282C33"
    border: "#2B3038"
    borderStrong: "#3B424D"
    textPrimary: "#F2F3F5"
    textSecondary: "#A1A7B3"
    textMuted: "#7E8591"
    accent:
      solid: "#C8371C"
      solidHover: "#D94226"
      foreground: "#FFFFFF"
      highlight: "#EB5638"
      subtleBg: "#2A1815"
    status:
      ready: "#2E9E63"
      warning: "#D98A1C"
      error: "#D9383A"
      sceneCut: "#E6A23C"
  light:
    canvas: "#F3F2EE"
    surface: "#FFFFFF"
    surfaceElevated: "#EAE8E2"
    surfaceActive: "#DFDCD4"
    border: "#D4D1C8"
    borderStrong: "#B5B1A6"
    textPrimary: "#141619"
    textSecondary: "#4A4F59"
    textMuted: "#616773"
    accent:
      solid: "#B83118"
      solidHover: "#9F2913"
      foreground: "#FFFFFF"
      highlight: "#B83118"
      subtleBg: "#FCECE8"
    status:
      ready: "#1E7B4B"
      warning: "#9E600B"
      error: "#B7282A"
      sceneCut: "#B87A14"

typography:
  fontFamily:
    display: "'Instrument Sans', 'Segoe UI', sans-serif"
    sans: "'IBM Plex Sans', 'Segoe UI', sans-serif"
    mono: "'IBM Plex Mono', 'Cascadia Mono', monospace"
  scale:
    wordmark:
      fontFamily: "{typography.fontFamily.display}"
      fontSize: "18px"
      fontWeight: 700
      letterSpacing: "-0.02em"
    screenTitle:
      fontFamily: "{typography.fontFamily.display}"
      fontSize: "20px"
      fontWeight: 600
      lineHeight: 1.25
      letterSpacing: "-0.015em"
    sectionLabel:
      fontFamily: "{typography.fontFamily.sans}"
      fontSize: "12px"
      fontWeight: 600
      lineHeight: 1.35
      letterSpacing: "0.02em"
    body:
      fontFamily: "{typography.fontFamily.sans}"
      fontSize: "13px"
      fontWeight: 400
      lineHeight: 1.5
    control:
      fontFamily: "{typography.fontFamily.sans}"
      fontSize: "13px"
      fontWeight: 500
      lineHeight: 1.2
    telemetry:
      fontFamily: "{typography.fontFamily.mono}"
      fontSize: "12px"
      fontWeight: 500
      lineHeight: 1.2
      fontVariantNumeric: "tabular-nums"

spacing:
  unit: "4px"
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  panelPadding: "16px"
  viewportMargin: "12px"

radii:
  none: "0px"
  sm: "4px"
  md: "6px"
  lg: "10px"
  viewport: "8px"
  control: "6px"
  buttonPrimary: "6px"
  badge: "4px"

elevation:
  flat: "none"
  popover: "0 8px 24px rgba(0, 0, 0, 0.36)"
  dialog: "0 16px 40px rgba(0, 0, 0, 0.48)"

motion:
  fast: "120ms"
  normal: "180ms"
  easing: "cubic-bezier(0.2, 0, 0, 1)"
  reducedMotion: "respect prefers-reduced-motion: reduce"

components:
  buttonPrimary:
    background: "{colors.dark.accent.solid}"
    backgroundHover: "{colors.dark.accent.solidHover}"
    color: "{colors.dark.accent.foreground}"
    radius: "{radii.buttonPrimary}"
    height: "36px"
    paddingX: "14px"
  buttonSecondary:
    background: "{colors.dark.surfaceElevated}"
    border: "1px solid {colors.dark.borderStrong}"
    color: "{colors.dark.textPrimary}"
    radius: "{radii.control}"
    height: "36px"
    paddingX: "12px"
  inputControl:
    background: "{colors.dark.canvas}"
    border: "1px solid {colors.dark.border}"
    borderFocus: "1px solid {colors.dark.accent.highlight}"
    radius: "{radii.control}"
    height: "34px"
  viewportFrame:
    background: "#090A0B"
    border: "1px solid {colors.dark.border}"
    radius: "{radii.viewport}"
---

# DESIGN.md: Motiq Desktop Studio

> **Design Read:** Reading this as a Windows-first AI video frame interpolation and super-resolution desktop studio for Anime and 3D Game creators, in a calm color-accurate dark broadcast studio language, dial `ENERGY 1 / RHYTHM 2 / MOTION 1`.

---

## 1. Brand Identity & Design Philosophy

**Motiq** is a precision video processing workstation, not a consumer marketing site and not a clone of SaaS dashboards. Every pixel of interface chrome exists to serve the video frame inside the viewport.

- **Logo Placeholder Policy (R-23):** Until a bespoke mark is explicitly commissioned, the brand identity is rendered strictly as the clean typographic wordmark **`Motiq`** in `Instrument Sans` Bold (`-0.02em` tracking). No invented geometric icons or generic AI sparkles are placed beside the name.
- **Identity Motif:** The **Frame-Tick Ruler** (a calibrated 1px timeline tick bar marking real frame cadence, scene cuts, and rational FPS conversion like `24000/1001 -> 60000/1001`). This visual motif belongs uniquely to temporal frame processing.
- **Dial Justification:**
  - **ENERGY 1 (Calm):** Anime colors, cel line-art, and HDR 3D game footage carry high visual density. Neutral, quiet chrome prevents eye fatigue and avoids skewing the user's judgment of color fidelity.
  - **RHYTHM 2 (Clear Hierarchy Break):** The Video Preview Viewport dominates the workspace (~60% to 65% area), paired asymmetrically with a focused right-hand Parameter Inspector and a compact bottom Render Queue & Telemetry Rail.
  - **MOTION 1 (Functional Only):** Transitions are limited to crisp hover/press state responses (`120ms` to `180ms`), smooth before/after split dragging, and timeline scrubbing. No idle pulses, floating elements, or decorative entrance choreography.

---

## 2. Color System & Written Rationale (R-01, R-21, R-25, R-29, R-31)

- **Why Dark Studio Default (R-21):** Color-grading, anime encoding, and HDR review suites use low-reflectance neutral charcoal surrounds (`#111214` canvas, `#17191C` panels, `#090A0B` viewport mat) so bright chrome never causes simultaneous contrast illusions on the video frame.
- **Full Light Mode Support (R-34):** A complete warm-paper neutral Light Studio mode (`#F3F2EE` canvas, `#FFFFFF` panels, `#141619` ink) is maintained alongside Dark Studio for daytime workflows. Both themes must pass WCAG AA on every control.
- **Core Palette Limit (R-29):** 2 neutral families (Charcoal Slate surfaces + Crisp Chalk ink) plus **1 deliberate accent**: **Signal Vermilion** (`#C8371C` solid fill with `#FFFFFF` ink at 5.2:1 AA contrast; `#EB5638` highlight on dark surfaces at 5.25:1 AA contrast).
- **Why Signal Vermilion:** Drawn from cinema camera tally markers and broadcast live-render indicators. Reserved strictly for the primary render action (`Start Render`), active timeline playhead, focused input outline, and active ROI mask handles. Never spread across every badge, border, or heading.
- **Explicitly Excluded:** Zero purple, violet, lavender, neon cyan, or blue-to-purple gradients anywhere in the interface.
- **Semantic Status Colors (State-Only):** Green (`#2E9E63`) for completed chunk/GPU ready, Amber (`#D98A1C`) for decode/render pressure or scene cut marker, Crimson (`#D9383A`) for failed job or OOM warning. Status dots appear ONLY beside real live state and never glow or pulse.

---

## 3. Typography & Written Rationale (R-06, R-31)

- **Display / Wordmark (`Instrument Sans`):** Sharp geometric terminals give screen titles and the `Motiq` wordmark distinct technical authority without defaulting to overused `Inter` or `Space Grotesk`.
- **UI Body & Controls (`IBM Plex Sans`):** Built for dense desktop toolbars and parameter forms; stays crisp at `12px` to `14px` in Windows ClearType rendering and supports both Indonesian and English copy cleanly.
- **Numeric Telemetry (`IBM Plex Mono` with `tabular-nums`):** Strictly scoped to live numbers that update rapidly (`FPS`, `RPT`, `WPT`, `QL`, `VRAM MB`, timecodes `00:01:24.080`, rational fractions `24000/1001`) so columns never jitter horizontally. Never used as decorative page titles.
- **Offline Bundling:** All `.woff2` font files are bundled inside the Tauri desktop app so typography never breaks offline.

---

## 4. Layout & Spatial Composition (R-05, R-12, R-14, C-3)

Motiq avoids generic "sidebar + 4 stat cards + donut chart + generic table" layouts. The application shell uses a compact left navigation rail (collapsible with `aria-expanded`, showing real active indicator by shape + weight + color) switching between three purpose-built workspaces:

1. **Render Studio (Default Screen):**
   - **Focal Point (Center-Left):** Deep matte video viewport (`#090A0B`) with drag-and-drop dropzone when empty, before/after split wipe handle, interactive **ROI HUD Mask** rectangle overlay (for 3D Game HUDs), and the **Frame-Tick Timeline** displaying detected scene cuts.
   - **Context Inspector (Right, 340px fixed on desktop, collapsible drawer on narrower windows):** Mode toggle (`Simple` vs `Expert`). Simple mode presents preset profiles tailored to Anime and 3D Games (`Anime Smooth 60fps`, `Anime 2s/3s Clean`, `Game 3D 120fps`, `Game Slow-Mo 4x`), target FPS, and output path. Expert mode organizes real parameters into clean divider-separated groups (no nested bordered boxes inside cards).
   - **Queue & Telemetry Strip (Bottom, collapsible):** Active render queue rows (filename, input -> output FPS, model, chunk progress, pause/resume/cancel controls) plus real-time bottleneck indicators (`RPT`, `WPT`, `QL`, Decode Pressure, Render Pressure). When empty, displays an honest empty state prompting the user to add a video or image sequence.
2. **Models & Hardware:**
   - Displays live output from `motiq-cli probe` (detected Windows GPU, active Execution Provider DirectML/CUDA/TensorRT, available FFmpeg hardware encoders AMF/NVENC/QSV), ONNX model installation status with SHA-256 verification, and a real local benchmark action.
3. **Toolbox:**
   - Direct utilities that operate on real files: `Merge / Resume Chunks`, `Extract Image Sequence`, `Video to GIF / WebP`, and `Quick Remux (Audio & ASS Subtitles)`.

---

## 5. Shapes, Elevation, Icons & Controls

- **Border Radius Discipline (R-11):** Technical, restrained radii (`4px` badges/ticks, `6px` inputs and buttons, `8px` video viewport, `10px` dialogs). Never apply full pill radius across inputs, cards, or toolbar buttons.
- **Flat Surfaces First (R-12, R-10, R-13):** Panels sit flat, separated by `1px` crisp borders (`#2B3038`) and structural spacing rather than heavy drop shadows. Shadows appear only on floating popovers and modals. Zero glassmorphism blur on panels and zero glow effects on buttons or borders.
- **Iconography (R-04):** Use **Phosphor Icons** (`regular` / `bold` weight, consistent `16px`/`18px` sizing) selected strictly for media-domain clarity (film strip, scissors for scene cut, bounding box for ROI HUD mask, layers for dedup, play/pause, folder). Zero emoji in UI copy or buttons.
- **Interactive Affordance & Accessibility (R-03, R-26, R-32, R-39):**
  - Every clickable control has `cursor: pointer`, distinct hover/active/disabled styling, keyboard reachability (`Tab`, `Enter`/`Space`, `Escape` for dialogs/drawers), and a high-contrast `2px` focus ring (`#EB5638` offset `2px`).
  - No dead or placebo buttons: if a Phase 5 control (such as GMFSS or Speed-Ramp curve) is visible before backend wiring, it must either be omitted until implemented or clearly marked disabled with `"Coming in Phase 5"` and a `// TODO` in code.
  - Every data view ships real Empty, Loading, and Error states stating the exact cause and recovery action (R-27).

---

## 6. Do's and Don'ts (Strict Guardrails)

- **Do** keep the video viewport as the single undisputed visual focal point of Render Studio.
- **Do** show real numbers from Rust telemetry (`motiq-pipeline`) and `ffprobe` only; never invent fake FPS, fake GPU percentages, or placeholder filenames like `anime_ep01_final.mkv` in empty views (R-17, R-38).
- **Do** use plain, specific Indonesian/English technical labels (`Mulai Render`, `Lanjutkan Chunk`, `Tandai Area HUD`) instead of generic buzzwords (`AI Powered`, `Seamless`, `Next Generation`, `Get Started`) (R-15, R-16).
- **Do** avoid em dashes in all UI copy and documentation (R-02).
- **Don't** wrap every parameter group in nested bordered cards; use typography, `1px` dividers, and `16px` structural spacing.
- **Don't** use blue-purple gradients, ambient background glows, decorative status dots, or fake terminal frames.

---

## 7. CSS Token Export (`tokens.css` Reference)

```css
:root,
[data-theme="dark"] {
  --bg-canvas: #111214;
  --bg-surface: #17191c;
  --bg-elevated: #1f2227;
  --bg-active: #282c33;
  --bg-viewport: #090a0b;

  --border-subtle: #2b3038;
  --border-strong: #3b424d;

  --text-primary: #f2f3f5;
  --text-secondary: #a1a7b3;
  --text-muted: #7e8591;

  --accent-solid: #c8371c;
  --accent-hover: #d94226;
  --accent-fg: #ffffff;
  --accent-highlight: #eb5638;
  --accent-subtle: #2a1815;

  --status-ready: #2e9e63;
  --status-warning: #d98a1c;
  --status-error: #d9383a;
  --status-cut: #e6a23c;

  --font-display: 'Instrument Sans', 'Segoe UI', sans-serif;
  --font-sans: 'IBM Plex Sans', 'Segoe UI', sans-serif;
  --font-mono: 'IBM Plex Mono', 'Cascadia Mono', monospace;

  --radius-sm: 4px;
  --radius-md: 6px;
  --radius-lg: 10px;
}

[data-theme="light"] {
  --bg-canvas: #f3f2ee;
  --bg-surface: #ffffff;
  --bg-elevated: #eae8e2;
  --bg-active: #dfdcd4;
  --bg-viewport: #111214;

  --border-subtle: #d4d1c8;
  --border-strong: #b5b1a6;

  --text-primary: #141619;
  --text-secondary: #4a4f59;
  --text-muted: #616773;

  --accent-solid: #b83118;
  --accent-hover: #9f2913;
  --accent-fg: #ffffff;
  --accent-highlight: #b83118;
  --accent-subtle: #fcece8;

  --status-ready: #1e7b4b;
  --status-warning: #9e600b;
  --status-error: #b7282a;
  --status-cut: #b87a14;
}
```
