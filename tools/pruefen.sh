#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -f "$dir/a.wav" "$dir/b.wav"; rmdir "$dir"' EXIT
single='Das Fenster im Wohnzimmer ist seit zehn Minuten geöffnet.'
./vivian -o "$dir/a.wav" "$single"
./vivian --kerne 2 -o "$dir/b.wav" "$single"
cmp "$dir/a.wav" "$dir/b.wav"
rm "$dir/a.wav" "$dir/b.wav"
text='Es ist 06:42 Uhr. Die Waschmaschine ist durch. Draußen sind es −3,5 °C. Achtung. Das Fenster im Obergeschoss ist noch offen. Danke.'
./vivian -o "$dir/a.wav" "$text"
if ./vivian --help | grep -q -- --hauch; then exit 1; fi
./vivian --kerne 2 -o "$dir/b.wav" "$text"
cmp "$dir/a.wav" "$dir/b.wav"
for f in "$dir/a.wav" "$dir/b.wav"; do
  test "$(head -c 4 "$f")" = RIFF
  test "$(wc -c < "$f")" -gt 48000
done
if ./vivian -o "$dir/a.wav" 'Test' 2>/dev/null; then exit 1; fi
echo 'Verified WAV output, segment order and overwrite protection.'
