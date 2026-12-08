#!/bin/sh
set -eu

source_audio="$1"
prepared_audio="$2"
shift 2

sox "$source_audio" -r 24000 -c 1 -b 16 "$prepared_audio"
exec "$@"
