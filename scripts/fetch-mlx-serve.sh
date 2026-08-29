#!/bin/sh
set -eu

workspace_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
runtime_dir="$workspace_dir/desktop/src-tauri/resources/mlx-serve-runtime"
version="v26.8.10"
archive_sha256="b42234cbb150b77c20995f166d2b4ffcb14178c243dffb2524e7f19f5b69e350"
binary_sha256="2f7e1191d8d3676f23b7cbb37919c09e2e80195de112786936142b2304bac4a8"
archive_url="https://github.com/ddalcu/mlx-serve/releases/download/$version/mlx-serve-bin-macos-arm64.tar.gz"

if [ -x "$runtime_dir/mlx-serve" ] && [ -f "$runtime_dir/.novelcast-version" ]; then
  installed_version=$(sed -n '1p' "$runtime_dir/.novelcast-version")
  installed_hash=$(shasum -a 256 "$runtime_dir/mlx-serve" | awk '{print $1}')
  if [ "$installed_version" = "$version" ] && [ "$installed_hash" = "$binary_sha256" ]; then
    exit 0
  fi
fi

temporary_dir=$(mktemp -d)
trap 'rm -rf -- "$temporary_dir"' EXIT HUP INT TERM
archive_path="$temporary_dir/mlx-serve.tar.gz"
if [ -n "${NOVELCAST_MLX_SERVE_ARCHIVE:-}" ]; then
  cp "$NOVELCAST_MLX_SERVE_ARCHIVE" "$archive_path"
else
  curl -fL --retry 4 --connect-timeout 20 "$archive_url" -o "$archive_path"
fi

actual_archive_hash=$(shasum -a 256 "$archive_path" | awk '{print $1}')
if [ "$actual_archive_hash" != "$archive_sha256" ]; then
  echo "mlx-serve archive checksum mismatch" >&2
  exit 1
fi

tar -xzf "$archive_path" -C "$temporary_dir"
source_dir="$temporary_dir/mlx-serve-macos-arm64"
actual_binary_hash=$(shasum -a 256 "$source_dir/mlx-serve" | awk '{print $1}')
if [ "$actual_binary_hash" != "$binary_sha256" ]; then
  echo "mlx-serve binary checksum mismatch" >&2
  exit 1
fi
chmod u+w "$source_dir"/lib/*

case "$runtime_dir" in
  "$workspace_dir"/desktop/src-tauri/resources/mlx-serve-runtime) ;;
  *) echo "refusing unexpected runtime path" >&2; exit 1 ;;
esac
rm -rf -- "$runtime_dir"
mkdir -p "$(dirname -- "$runtime_dir")"
mv "$source_dir" "$runtime_dir"
printf '%s\n' "$version" > "$runtime_dir/.novelcast-version"
