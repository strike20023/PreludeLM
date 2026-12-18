#!/usr/bin/env zsh
set -eu
exec zsh "${0:A:h}/run.zsh" bench "$@"
