#!/usr/bin/env bash
# One category per invocation. See README.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TTT_SCENE_CACHE="${TTT_SCENE_CACHE:-$ROOT/tmp/cache}"
export TMPDIR="$TTT_SCENE_CACHE/tmp"
mkdir -p "$TMPDIR"
if [[ $# == 0 ]]; then set -- --help; fi
case "$1" in
    quick-start) module=ttt_scene.video; shift ;;
    edit) module=ttt_scene.edit_scene; shift ;;
    shared) module=ttt_scene.explore; shift ;;
    live) module=demo.launch; shift ;;
    *) module=ttt_scene.video ;;
esac
exec "${TTT_SCENE_PYTHON:-python}" -B -m "$module" "$@"
