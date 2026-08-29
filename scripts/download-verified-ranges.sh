#!/bin/sh
set -eu

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
  echo "usage: $0 URL SIZE SHA256 PREFIX_FILE OUTPUT_FILE [CONNECTIONS]" >&2
  exit 2
fi

url=$1
expected_size=$2
expected_sha=$3
prefix_file=$4
output_file=$5
connections=${6:-12}

case "$expected_size:$connections" in
  *[!0-9:]* | :* | *:) echo "size and connections must be positive integers" >&2; exit 2 ;;
esac

prefix_size=$(stat -f %z "$prefix_file")
if [ "$prefix_size" -le 0 ] || [ "$prefix_size" -ge "$expected_size" ]; then
  echo "prefix size is outside the expected range" >&2
  exit 2
fi

parts_dir="${output_file}.novelcast-ranges"
mkdir -p "$parts_dir"

remaining=$((expected_size - prefix_size))
chunk_size=$(((remaining + connections - 1) / connections))
start=$prefix_size
pids=""
manifest="$parts_dir/manifest"
: > "$manifest"

download_range() {
  range_start=$1
  range_end=$2
  part=$3
  expected_part_size=$((range_end - range_start + 1))
  chunk="${part}.chunk"
  no_progress=0

  if [ -f "$part" ] && [ "$(stat -f %z "$part")" -gt "$expected_part_size" ]; then
    rm -f "$part"
  fi
  touch "$part"

  while :; do
    current_size=$(stat -f %z "$part")
    if [ "$current_size" -eq "$expected_part_size" ]; then
      return 0
    fi
    if [ "$current_size" -gt "$expected_part_size" ]; then
      echo "range grew beyond expected size at $range_start-$range_end" >&2
      return 1
    fi

    next_byte=$((range_start + current_size))
    rm -f "$chunk"
    curl_status=0
    curl \
      --http1.1 \
      --fail \
      --silent \
      --show-error \
      --location \
      --connect-timeout 20 \
      --max-time 120 \
      --range "$next_byte-$range_end" \
      --output "$chunk" \
      "$url" || curl_status=$?

    if [ -s "$chunk" ]; then
      cat "$chunk" >> "$part"
    fi
    rm -f "$chunk"

    new_size=$(stat -f %z "$part")
    if [ "$new_size" -gt "$current_size" ]; then
      no_progress=0
    else
      no_progress=$((no_progress + 1))
    fi
    if [ "$no_progress" -ge 12 ]; then
      echo "range made no progress at $range_start-$range_end (curl $curl_status)" >&2
      return 1
    fi
  done
}

stop_children() {
  for pid in $pids; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap stop_children HUP INT TERM

while [ "$start" -lt "$expected_size" ]; do
  end=$((start + chunk_size - 1))
  if [ "$end" -ge "$expected_size" ]; then
    end=$((expected_size - 1))
  fi
  part="$parts_dir/$(printf '%012d' "$start").part"
  printf '%s %s %s\n' "$start" "$end" "$part" >> "$manifest"
  download_range "$start" "$end" "$part" &
  pids="$pids $!"
  start=$((end + 1))
done

download_failed=0
for pid in $pids; do
  if ! wait "$pid"; then
    download_failed=1
  fi
done
if [ "$download_failed" -ne 0 ]; then
  echo "one or more download ranges failed" >&2
  exit 1
fi

while read -r range_start range_end part; do
  expected_part_size=$((range_end - range_start + 1))
  actual_part_size=$(stat -f %z "$part")
  if [ "$actual_part_size" -ne "$expected_part_size" ]; then
    echo "range size mismatch at $range_start-$range_end" >&2
    exit 1
  fi
done < "$manifest"

assembled="$parts_dir/assembled"
cp "$prefix_file" "$assembled"
while read -r _range_start _range_end part; do
  cat "$part" >> "$assembled"
done < "$manifest"

actual_size=$(stat -f %z "$assembled")
if [ "$actual_size" -ne "$expected_size" ]; then
  echo "assembled file size mismatch" >&2
  exit 1
fi
actual_sha=$(shasum -a 256 "$assembled" | awk '{print $1}')
if [ "$actual_sha" != "$expected_sha" ]; then
  echo "assembled file checksum mismatch" >&2
  exit 1
fi

mv "$assembled" "$output_file"
rm -f "$prefix_file"
find "$parts_dir" -type f -delete
rmdir "$parts_dir"
echo "$output_file"
