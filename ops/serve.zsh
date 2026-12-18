#!/usr/bin/env zsh
set -eu
source "${0:A:h}/env.zsh"
ulimit -c 0
if [[ -f "$cu/lib/libcudart.so.13" && ! -e "$PRELUDE_RUNTIME/lib/libcudart.so" ]]; then
  mkdir -p "$PRELUDE_RUNTIME/lib"
  ln -s "$cu/lib/libcudart.so.13" "$PRELUDE_RUNTIME/lib/libcudart.so"
fi
exec "$PRELUDE_PYTHON" -m preludelm.serve --model "$PRELUDE_MODEL" "$@"
