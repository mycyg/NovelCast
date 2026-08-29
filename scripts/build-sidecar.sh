#!/bin/sh
set -eu

workspace_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
tauri_dir="$workspace_dir/desktop/src-tauri"
build_dir="$workspace_dir/build/sidecar"
target_triple=$(rustc -vV | awk '/host:/ {print $2}')

mkdir -p "$tauri_dir/binaries" "$build_dir"
sidecar_target="$tauri_dir/binaries/novelcast-backend-$target_triple"
uv_target="$tauri_dir/binaries/uv-$target_triple"

backend_changed=false
if [ ! -f "$sidecar_target" ]; then
  backend_changed=true
elif find "$workspace_dir/backend" -type f -name '*.py' -newer "$sidecar_target" -print -quit | grep -q .; then
  backend_changed=true
else
  for dependency in "$workspace_dir/pyproject.toml" "$workspace_dir/uv.lock"; do
    if [ -f "$dependency" ] && [ "$dependency" -nt "$sidecar_target" ]; then
      backend_changed=true
      break
    fi
  done
fi

if [ "$backend_changed" = false ]; then
  cp "$(command -v uv)" "$uv_target"
  chmod 755 "$sidecar_target" "$uv_target"
  exit 0
fi

cd "$workspace_dir"
uv run --extra package pyinstaller \
  --noconfirm \
  --clean \
  --onefile \
  --name novelcast-backend \
  --distpath "$build_dir/dist" \
  --workpath "$build_dir/work" \
  --specpath "$build_dir" \
  --collect-all ebooklib \
  --copy-metadata mcp \
  --collect-all sqlite_vec \
  --collect-all imageio_ffmpeg \
  --collect-all mlx \
  --copy-metadata mlx-audio \
  --copy-metadata mlx-lm \
  --copy-metadata modelscope-hub \
  --hidden-import mlx_audio.tts.models.qwen3_tts.qwen3_tts \
  --hidden-import mlx_audio.stt.models.qwen3_asr.qwen3_asr \
  --hidden-import mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner \
  --hidden-import mlx_audio.music.models.minimax_music3 \
  --hidden-import mlx_lm.models.qwen3 \
  --hidden-import mlx_lm.tool_parsers.json_tools \
  --hidden-import modelscope_hub.compat.snapshot_download \
  --hidden-import novelcast.enhancement_worker \
  --hidden-import novelcast.speaker_embedding_worker \
  --hidden-import novelcast.stable_audio_worker \
  --hidden-import novelcast.music3_worker \
  backend/sidecar_entry.py
cp "$build_dir/dist/novelcast-backend" "$sidecar_target"
cp "$(command -v uv)" "$uv_target"
chmod 755 "$sidecar_target" "$uv_target"
