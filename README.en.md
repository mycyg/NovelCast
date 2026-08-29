<div align="center">
  <img src="desktop/src-tauri/icons/icon.png" width="96" alt="NovelCast">
  <h1>NovelCast</h1>
  <p><strong>Keep long-form stories continuous in sound</strong></p>
  <p>
    <a href="README.md">简体中文</a> ·
    <strong>English</strong> ·
    <a href="README.ja.md">日本語</a>
  </p>
</div>

> [!CAUTION]
> ## Check the requirements before downloading
>
> **NovelCast currently requires an Apple Silicon Mac (M1 or newer) running macOS 26.2 or later. There is no working package for Intel Macs, Windows, or Linux yet.**
>
> **This is a working demo built in one day.** The end-to-end path covers novel import, chapter adaptation, character voices, music and effects, multitrack mixing, QA, and review. It remains experimental software and does not promise production-grade stability.

| Mode | Unified memory | Recommended free disk | What to expect |
|---|---:|---:|---|
| UI, workflow, and fake-provider tests | 16 GB | 10 GB | Runs the workflow without producing real media |
| Remote LLM + local TTS / ASR | 16–24 GB | 25 GB | Practical way to try the core production path |
| Local text, TTS, retrieval, and ASR | 32 GB | 40 GB | Most tasks work with serialized model loading |
| Complete local model set, including Music3 | **64 GB** | **60 GB+** | Recommended configuration |

The full catalog downloads roughly **35 GB** of model weights, and project intermediates need additional space. On an 8 GB Mac, an Intel Mac, or a machine that cannot run macOS 26.2, watch the film and inspect the code before attempting any model download.

<p align="center">
  <a href="https://github.com/mycyg/NovelCast/releases/latest"><strong>Download the macOS demo</strong></a>
  ·
  <a href="#run-from-source"><strong>Run from source</strong></a>
  ·
  <a href="https://github.com/mycyg/NovelCast/issues"><strong>Report an issue</strong></a>
</p>

---

> **Voices can be generated. Continuity has to be guarded.**

NovelCast is a local-first audio-drama production studio for Apple Silicon. It turns a long novel into a recoverable chapter graph where source evidence, character identity, story memory, locked voices, and editable audio projects share one timeline.

## 96-second introduction film

<a href="https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-introduction.mp4">
  <img src="docs/assets/readme/video-cover.jpg" alt="NovelCast 96-second introduction film" width="100%">
</a>

[▶ Play the 720p film](https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-introduction.mp4)
·
[⬇ Download the high-bitrate 1080p film](https://github.com/mycyg/NovelCast/releases/download/v0.1.0/NovelCast-introduction-1080p.mp4)

The film combines male and female narration, real product UI, a Three.js story filament, and a complete score. It includes selectable Chinese, English, and Japanese subtitle tracks.

## Audio demo

### Chapter 3 opening (5:49)

[🎧 Play the MP3 in your browser](https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-chapter-03-master.mp3)
·
[Download the audio](media/demo/novelcast-chapter-03-master.mp3)

The master includes narration, character dialogue, inner voice, music, sound effects, and multitrack mixing. It demonstrates identity-based voice routing and chapter continuity.

## Interface

<table>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/01-chapter-map.png" alt="Chapter map"><br><strong>Chapter map</strong>: book-wide nodes, production state, and review policy.</td>
    <td width="50%"><img src="docs/assets/screenshots/02-script-identity.png" alt="Identity and script"><br><strong>Identity and script</strong>: speakers, narration, inner voice, and current identities stay bound together.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/03-review-playing.png" alt="Multitrack review"><br><strong>Multitrack review</strong>: dialogue, music, and effects play back on one timeline.</td>
    <td width="50%"><img src="docs/assets/screenshots/04-story-bible.png" alt="Story bible"><br><strong>Story bible</strong>: character state, relationship changes, and unresolved threads are written back after approval.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/05-models.png" alt="Model manager"><br><strong>Voice and models</strong>: weights, licenses, sources, and resource estimates in one place.</td>
    <td width="50%"><img src="docs/assets/screenshots/06-onboarding.png" alt="Production journey"><br><strong>Production journey</strong>: map the story, cast voices, produce a chapter, and review the result.</td>
  </tr>
</table>

## What must a long story remember?

> **Generating a line is a capability. Carrying a whole novel is a responsibility.**

Characters grow, lose, hide, and change sides. Their voices move with those experiences. NovelCast records who a character is at that moment and why that person should sound this way now.

> **A voice is testimony left behind by a character's experience.**

Every line retains a source reference or an explicit adaptation mark. Every review keeps edits, model choices, and failure records. Character state, relationships, and unresolved threads move forward only after a chapter is approved.

> **Creation may take risks. The production system must preserve a way back.**

## Production path

```mermaid
flowchart LR
    A[Local novel] --> B[Chapter split / source_ref]
    B --> C[Book map / characters / story bible]
    C --> D[Retrieval and evidence checks]
    D --> E[Scenes and audio-drama script]
    E --> F[Identity / continuity gate]
    F --> G[TTS / BGM / SFX]
    G --> H[Tracks / ducking / QA]
    H --> I{Creator review}
    I -->|Approve| J[Commit story-memory revision]
    I -->|Edit| K[Rerun current chapter]
    J --> L[WAV / MP3 / stems / manifest]
```

### Working capabilities

- Import TXT, Markdown, DRM-free EPUB, DOCX, text PDF, HTML, RTF, chapter folders, and ZIP archives.
- Stable `source_ref` values, line provenance, adaptation marks, and auditable retrieval receipts.
- SQLite FTS5 / sqlite-vec hybrid retrieval constrained to evidence from earlier chapters.
- Character cards, identity routing, and Qwen3-TTS design, cloning, and preset voices.
- Separate dialogue, inner voice, narration, music, and SFX tracks with ducking and review.
- ASR back-checks for missing or incorrect words, voice consistency, and accidental vocals in music.
- SQLite WAL job queue with recovery, cancellation, cache keys, chapter reruns, and dependency invalidation.
- 48 kHz / 24-bit WAV masters, MP3, stems, cue sheets, and production manifests.
- DeepSeek / OpenAI-compatible remote text providers and local MLX audio providers.
- macOS Keychain credentials, loopback-only API binding, and a fresh bearer token at every launch.

## Download the demo

Go to [GitHub Releases](https://github.com/mycyg/NovelCast/releases/latest) and download `NovelCast_0.1.0_aarch64.dmg`.

> [!WARNING]
> The current macOS package is not signed or notarized by Apple. If Gatekeeper blocks the first launch, right-click the app in Finder and choose **Open**. Download it only from this repository's Releases page.

Model weights are not bundled. On first use, open **Voice & Models**, review the upstream license, and download only what you need.

## Run from source

### Environment

- Apple Silicon Mac
- macOS 26.2+
- Python 3.12
- Node.js 22
- Rust stable
- [`uv`](https://docs.astral.sh/uv/)

### Validate the backend workflow

```bash
git clone https://github.com/mycyg/NovelCast.git
cd NovelCast
uv sync --python 3.12 --extra dev
uv run novelcast serve --fake-providers --print-token
```

The fake provider produces deterministic tones and structured test data for contract, queue, and export validation.

### Start the desktop app

```bash
cd desktop
npm install
npm run tauri dev
```

Tauri starts the Python sidecar, injects a one-time token, and passes required credentials from macOS Keychain into process memory.

## Default models

| Role | Default | Download / estimated memory |
|---|---|---:|
| Local story editing | Qwen3 4B Instruct 4-bit | 2.4 / 4 GB |
| Voice design | Qwen3-TTS VoiceDesign 1.7B 8-bit | 2.9 / 5 GB |
| Locked character voice | Qwen3-TTS Base 1.7B 8-bit | 2.9 / 5 GB |
| Preset and emotional voices | Qwen3-TTS CustomVoice 1.7B 8-bit | 3.1 / 5 GB |
| Long-form retrieval | Qwen3 Embedding 0.6B 8-bit | 0.7 / 1.5 GB |
| Speech enhancement | MossFormer2 MLX FP16 | 0.3 / 1.2 GB |
| Local music | MiniMax Music3 MLX 8-bit | 14.2 / 20 GB |
| SFX / fallback music | Stable Audio 3 Small | 2.9 / 4 GB |
| Listening QA | Qwen3 ASR / Whisper / ECAPA | 5.2 / 7.5 GB |

Exact revisions, required files, licenses, and sources live in [`models/catalog.json`](models/catalog.json). Heavy jobs run serially by default to protect unified memory.

## Tests

```bash
uv run ruff check backend
uv run pytest
cd desktop && npm test && npm run build
cargo check --manifest-path desktop/src-tauri/Cargo.toml
```

## Repository map

```text
backend/                 FastAPI core, providers, job queue, and production pipeline
desktop/                 React + Tauri v2 desktop studio
models/catalog.json      Pinned model catalog and resource estimates
scripts/                 Sidecar build, model conversion, and runtime utilities
media/demo/              Introduction film and audio-drama demo
docs/assets/             README screenshots and media cover
```

## Security and voice rights

- Provider credentials are stored in macOS Keychain, never in project files.
- The local API binds only to `127.0.0.1` and receives a fresh bearer token on launch.
- Reference voices stay local. Users must ensure every voice source and use is lawful, compliant, and authorized.
- Revoke any exposed API key immediately and replace it.

See [SECURITY.md](SECURITY.md).

## License

Application source is available under the [MIT License](LICENSE). Model weights, FFmpeg, and runtimes keep their upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

**NovelCast grew into a working demo in one day. It is young, but it can already help a story speak—and try to remember how the next chapter should continue.**
