<div align="center">
  <img src="desktop/src-tauri/icons/icon.png" width="96" alt="NovelCast">
  <h1>NovelCast</h1>
  <p><strong>長編の物語を、声の中で繋ぎ続ける</strong></p>
  <p>
    <a href="README.md">简体中文</a> ·
    <a href="README.en.md">English</a> ·
    <strong>日本語</strong>
  </p>
</div>

> [!CAUTION]
> ## ダウンロード前に必ず動作要件を確認してください
>
> **NovelCast は現在、Apple Silicon Mac（M1 以降）と macOS 26.2 以降のみ対応しています。Intel Mac、Windows、Linux 向けの実用パッケージはまだありません。**
>
> **これは 1 日で作られた、実際に動く Demo です。** 小説の取り込み、章ごとの脚色、キャラクターボイス、音楽と効果音、マルチトラック混音、QA、レビューまでの流れは接続済みです。ただし、まだ実験的なソフトウェアであり、本番運用レベルの安定性は保証しません。

| 使い方 | ユニファイドメモリ | 推奨空き容量 | 実際の体験 |
|---|---:|---:|---|
| UI、ワークフロー、偽 Provider のテスト | 16 GB | 10 GB | 実メディアの生成なしで流れを確認 |
| リモート LLM + ローカル TTS / ASR | 16–24 GB | 25 GB | 中核の制作フローを体験 |
| ローカルテキスト、TTS、検索、ASR | 32 GB | 40 GB | モデルを直列に読み込めば大半の作業が可能 |
| Music3 を含む完全ローカル構成 | **64 GB** | **60 GB+** | 推奨構成 |

全モデルのウェイトは約 **35 GB** で、制作中間ファイルにも追加容量が必要です。8 GB メモリの Mac、Intel Mac、macOS 26.2 を利用できない環境では、先に紹介映像とソースコードをご覧ください。

<p align="center">
  <a href="https://github.com/mycyg/NovelCast/releases/latest"><strong>macOS Demo をダウンロード</strong></a>
  ·
  <a href="#ソースから実行"><strong>ソースから実行</strong></a>
  ·
  <a href="https://github.com/mycyg/NovelCast/issues"><strong>問題を報告</strong></a>
</p>

---

> **声は生成できる。連続性は守らなければならない。**

NovelCast は Apple Silicon 向けのローカル優先オーディオドラマ制作スタジオです。長編小説を復旧可能な章グラフに分解し、原文の証拠、人物のアイデンティティ、物語の記憶、固定された声、編集可能な音声プロジェクトを一つのタイムラインに置きます。

## 96 秒の紹介映像

<a href="https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-introduction.mp4">
  <img src="docs/assets/readme/video-cover.jpg" alt="NovelCast 96 秒紹介映像" width="100%">
</a>

[▶ 720p 映像を再生](https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-introduction.mp4)
·
[⬇ 1080p 高ビットレート版](https://github.com/mycyg/NovelCast/releases/download/v0.1.0/NovelCast-introduction-1080p.mp4)

男女両方のナレーション、実際の UI、Three.js の物語フィラメント、完成した音楽を収録しています。中国語、英語、日本語の切り替え字幕付きです。

## オーディオ Demo

### 第三章・導入部（5:49）

[🎧 ブラウザで MP3 を再生](https://raw.githubusercontent.com/mycyg/NovelCast/main/media/demo/novelcast-chapter-03-master.mp3)
·
[音声をダウンロード](media/demo/novelcast-chapter-03-master.mp3)

ナレーション、人物の会話、心の声、音楽、効果音、マルチトラック混音を含む完成音源です。アイデンティティに基づく声のルーティングと章を跨ぐ連続性を確認できます。

## インターフェース

<table>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/01-chapter-map.png" alt="章マップ"><br><strong>章マップ</strong>：作品全体のノード、制作状態、レビュー方針。</td>
    <td width="50%"><img src="docs/assets/screenshots/02-script-identity.png" alt="アイデンティティと台本"><br><strong>アイデンティティと台本</strong>：話者、ナレーション、心の声、現在の立場を結びつけます。</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/03-review-playing.png" alt="マルチトラックレビュー"><br><strong>マルチトラックレビュー</strong>：会話、音楽、効果音を一つのタイムラインで確認します。</td>
    <td width="50%"><img src="docs/assets/screenshots/04-story-bible.png" alt="ストーリーバイブル"><br><strong>ストーリーバイブル</strong>：人物の状態、関係の変化、未解決の伏線を書き戻します。</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/05-models.png" alt="モデル管理"><br><strong>声とモデル</strong>：ウェイト、ライセンス、入手先、リソース予測を一元管理。</td>
    <td width="50%"><img src="docs/assets/screenshots/06-onboarding.png" alt="制作ジャーニー"><br><strong>制作ジャーニー</strong>：物語を整理し、声を決め、章を制作し、完成音源をレビュー。</td>
  </tr>
</table>

## 長編が記憶すべきこと

> **一行を生成するのは能力。長編全体を背負うのは責任。**

人物は成長し、失い、隠し、立場を変えます。声もその経験とともに進みます。NovelCast は、その時点で人物が誰なのか、なぜ今その声で話すのかを記録します。

> **声は、人物の経験が残した証言だ。**

すべての台詞に原文参照または明確な脚色マークが残ります。レビューには修正、モデル選択、失敗履歴が残ります。人物の状態、関係、未解決の伏線は、章が承認されてから次へ進みます。

> **創作は冒険できる。制作システムは戻れる道を残さなければならない。**

## 制作フロー

```mermaid
flowchart LR
    A[ローカル小説] --> B[章分割 / source_ref]
    B --> C[全書マップ / 人物 / ストーリーバイブル]
    C --> D[検索と証拠検証]
    D --> E[シーンとオーディオドラマ台本]
    E --> F[アイデンティティ / 連続性ゲート]
    F --> G[TTS / BGM / SFX]
    G --> H[トラック / ducking / QA]
    H --> I{制作者レビュー}
    I -->|承認| J[物語メモリ revision を確定]
    I -->|修正| K[現在の章を再実行]
    J --> L[WAV / MP3 / stems / manifest]
```

### 動作している機能

- TXT、Markdown、DRM なし EPUB、DOCX、テキスト PDF、HTML、RTF、章フォルダ、ZIP の取り込み。
- 安定した `source_ref`、台詞の出典、脚色マーク、監査可能な検索レシート。
- SQLite FTS5 / sqlite-vec のハイブリッド検索。現在の章には過去章の証拠だけを提供。
- キャラクターカード、アイデンティティルーティング、Qwen3-TTS の声設計 / クローン / プリセット。
- 会話、心の声、ナレーション、音楽、SFX の分離トラックと ducking。
- ASR による欠落 / 誤読、声の一貫性、音楽中の予期しない人声のチェック。
- SQLite WAL ジョブキュー、復旧、キャンセル、キャッシュキー、章再実行、依存失効。
- 48 kHz / 24-bit WAV マスター、MP3、stems、cue sheet、制作 manifest。
- DeepSeek / OpenAI-compatible リモートテキスト Provider とローカル MLX 音声 Provider。
- macOS Keychain による認証情報保管、loopback のみの API、起動ごとの新しい bearer token。

## Demo をダウンロード

[GitHub Releases](https://github.com/mycyg/NovelCast/releases/latest) から `NovelCast_0.1.0_aarch64.dmg` をダウンロードしてください。

> [!WARNING]
> 現在の macOS パッケージは Apple の署名・公証を受けていません。Gatekeeper が初回起動を防いだ場合は、Finder でアプリを右クリックし、**開く** を選んでください。本リポジトリの Releases 以外から入手しないでください。

モデルウェイトは同梱されません。初回利用時に **声とモデル** を開き、上流ライセンスを確認して必要なものだけをダウンロードしてください。

## ソースから実行

### 環境

- Apple Silicon Mac
- macOS 26.2+
- Python 3.12
- Node.js 22
- Rust stable
- [`uv`](https://docs.astral.sh/uv/)

### バックエンドフローだけを検証

```bash
git clone https://github.com/mycyg/NovelCast.git
cd NovelCast
uv sync --python 3.12 --extra dev
uv run novelcast serve --fake-providers --print-token
```

偽 Provider は、契約、キュー、エクスポートを検証するための決定的な短いトーンと構造化テストデータを生成します。

### デスクトップアプリを起動

```bash
cd desktop
npm install
npm run tauri dev
```

Tauri は Python sidecar を起動し、一回限りのトークンを注入し、macOS Keychain から必要な認証情報をプロセスメモリに渡します。

## デフォルトモデル

| 用途 | デフォルト | ダウンロード / 推定メモリ |
|---|---|---:|
| ローカル物語編集 | Qwen3 4B Instruct 4-bit | 2.4 / 4 GB |
| 声設計 | Qwen3-TTS VoiceDesign 1.7B 8-bit | 2.9 / 5 GB |
| 固定キャラクターボイス | Qwen3-TTS Base 1.7B 8-bit | 2.9 / 5 GB |
| プリセット / 感情ボイス | Qwen3-TTS CustomVoice 1.7B 8-bit | 3.1 / 5 GB |
| 長編検索 | Qwen3 Embedding 0.6B 8-bit | 0.7 / 1.5 GB |
| 音声強調 | MossFormer2 MLX FP16 | 0.3 / 1.2 GB |
| ローカル音楽 | MiniMax Music3 MLX 8-bit | 14.2 / 20 GB |
| SFX / 代替音楽 | Stable Audio 3 Small | 2.9 / 4 GB |
| 聴取 QA | Qwen3 ASR / Whisper / ECAPA | 5.2 / 7.5 GB |

正確な revision、必要ファイル、ライセンス、入手先は [`models/catalog.json`](models/catalog.json) にあります。大きなジョブはユニファイドメモリを守るためデフォルトで直列実行されます。

## テスト

```bash
uv run ruff check backend
uv run pytest
cd desktop && npm test && npm run build
cargo check --manifest-path desktop/src-tauri/Cargo.toml
```

## リポジトリ構成

```text
backend/                 FastAPI コア、Provider、ジョブキュー、制作パイプライン
desktop/                 React + Tauri v2 デスクトップスタジオ
models/catalog.json      固定モデルカタログとリソース予測
scripts/                 sidecar ビルド、モデル変換、ランタイムツール
media/demo/              紹介映像とオーディオドラマ Demo
docs/assets/             README スクリーンショットとメディアカバー
```

## セキュリティと声の権利

- Provider の認証情報は macOS Keychain に保存され、プロジェクトファイルには書き込まれません。
- ローカル API は `127.0.0.1` のみにバインドし、起動ごとに新しい bearer token を使います。
- 参照音声はローカルに残ります。音声の入手先と利用が合法・適法・許諾済みであることを利用者が確認してください。
- 漏洩した API Key はただちに失効させ、新しい Key に交換してください。

詳細は [SECURITY.md](SECURITY.md) を参照してください。

## ライセンス

アプリケーションのソースコードは [MIT License](LICENSE) で公開されています。モデルウェイト、FFmpeg、ランタイムはそれぞれの上流ライセンスを保持します。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

---

**NovelCast は 1 日で育った Demo です。まだ若いけれど、すでに物語を声にし、次の章をどう続けるべきかを記憶しようとしています。**
