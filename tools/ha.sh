#!/bin/sh
set -eu
image=$1
bin=$2
sed "s|'/opt/vivian/bin/python','/app/vivian_wyoming.py'|'/app/vivian','--server'|" referenz/ha_client.py |
docker run --rm -i --read-only --network none --cap-drop=ALL --cpus=1 --memory=640m --tmpfs /tmp:rw,noexec,nosuid,size=24m --mount "type=bind,src=$bin,dst=/app/vivian,readonly" "$image" sh -ec '
export VIVIAN_ESPEAK=$(/opt/vivian/bin/python -c "import espeakng_loader as e;print(e.get_library_path())")
export VIVIAN_DATA=$(/opt/vivian/bin/python -c "import espeakng_loader as e;print(e.get_data_path())")
exec python - --kerne 2'
