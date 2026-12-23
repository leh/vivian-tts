#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -f "$dir/a.wav" "$dir/h.wav" "$dir/b.wav"; rmdir "$dir"' EXIT
text='Es ist 06:42 Uhr. Draußen sind es −3,5 °C.'
./vivian -o "$dir/a.wav" "$text"
./vivian --hauch -o "$dir/h.wav" "$text"
./vivian --kerne 2 -o "$dir/b.wav" "$text"
cmp "$dir/a.wav" "$dir/b.wav"
if cmp -s "$dir/a.wav" "$dir/h.wav"; then exit 1; fi
for f in "$dir/a.wav" "$dir/h.wav"; do
  test "$(head -c 4 "$f")" = RIFF
  test "$(wc -c < "$f")" -gt 48000
done
if ./vivian -o "$dir/a.wav" 'Test' 2>/dev/null; then exit 1; fi
echo 'Verified WAV output, both styles, segment order and overwrite protection.'
