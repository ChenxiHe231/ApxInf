#!/usr/bin/env bash
# Launch the pinned AIOS image while preserving its MCP helpers and schemas.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 MODEL_BASE_URL TIMELINE_ROOT" >&2
  echo "example MODEL_BASE_URL: http://10.30.15.174:48119/v1" >&2
  exit 2
fi

model_base_url=$1
mkdir -p "$2/detailed"
timeline_root=$(cd "$2" && pwd)
printf 'startup\n' > "$timeline_root/current_tag"

docker_context=${AIOS_DOCKER_CONTEXT:-colima-aios-x86}
image=${AIOS_IMAGE:-aios:three-flow-repair-20261113}
container_name=${AIOS_CONTAINER_NAME:-aios-qwen35-range-online}
host_port=${AIOS_HOST_PORT:-8081}
# The pinned profile advertises playlist/recommendation readers, but its
# CloudMusic MCP defaults to search-only. Expose the implemented read-only
# surface so those instructions have real schemas; keep writes/login/client
# playback outside this demo allowlist. An explicit operator override wins.
cloudmusic_tools=${AIOS_CLOUDMUSIC_TOOLS:-cloud_music_status,cloud_music_search,cloud_music_get_daily_recommend,cloud_music_my_playlists,cloud_music_playlist_detail,cloud_music_album_info,cloud_music_artist_info,cloud_music_my_subscriptions}

# The companion fixture helper may start a fake IVI only on containers explicitly
# marked for simulation. Real device launches keep their existing behavior.
# Keep the 64K/4096 model budget and preserve the image's MCP scripts.
# Bind only timeline outputs; mounting the whole /opt/aios-prec hides
# rr_mcp.py, mock_mcp.py and schemas, leaving MCP tools unavailable.
# Give dsh a feasible
# compaction budget and enough time for real multi-step MCP turns. These
# settings must be held identical for any baseline-vs-candidate comparison.
exec docker --context "$docker_context" run --rm --pull=never \
  --platform linux/amd64 --name "$container_name" \
  --label "apxinf.aios-demo-simulation=${AIOS_DEMO_SIMULATION:-0}" \
  -p "${host_port}:8080" \
  -v "$timeline_root/detailed:/opt/aios-prec/detailed" \
  -v "$timeline_root/current_tag:/opt/aios-prec/current_tag" \
  -e AIOS_LLM_MODEL_TYPE=local \
  -e "AIOS_CLOUDMUSIC_TOOLS=$cloudmusic_tools" \
  -e "AIOS_LOCAL_LLM_BASE_URL=$model_base_url" \
  -e AIOS_LOCAL_LLM_MODEL=qwen3.6-35b-a3b \
  -e AIOS_HARNESS_ENABLED=true \
  -e AIOS_HARNESS_CONTEXT_WINDOW=65536 \
  -e AIOS_HARNESS_MAX_TOKENS=4096 \
  -e AIOS_HARNESS_COMPACTION_HEADROOM_TOKENS=0 \
  -e AIOS_HARNESS_COMPACTION_MAX_TOKENS=0 \
  -e AIOS_HARNESS_TIMEOUT_SECONDS=600 \
  -e AIOS_HARNESS_INIT_TIMEOUT_SECONDS=120 \
  -e AIOS_LOCAL_LLM_TIMEOUT=600 \
  "$image"
