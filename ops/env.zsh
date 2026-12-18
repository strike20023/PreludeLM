# Optional colocated runtime. Otherwise use the caller's Python environment.
export ROOT=${${(%):-%x}:A:h:h}
export PRELUDE_RUNTIME=${PRELUDE_RUNTIME:-$ROOT/runtime}
export PRELUDE_MODEL=${PRELUDE_MODEL:-$PRELUDE_RUNTIME/model}
export PRELUDE_ENGINE_PORT=${PRELUDE_ENGINE_PORT:-18794}
export PRELUDE_PYTHON=${PRELUDE_PYTHON:-python3}
if [[ -x "$PRELUDE_RUNTIME/.venv/bin/python" ]]; then
  export PATH=$PRELUDE_RUNTIME/.venv/bin:$PATH
fi
export PRELUDE_SGLANG_SRC=${PRELUDE_SGLANG_SRC:-$PRELUDE_RUNTIME/sglang-refs-pull-55182-head/python}
cu="$PRELUDE_RUNTIME/.venv/lib/python3.12/site-packages/nvidia/cu13"
if [[ -d "$cu" ]]; then
  export CUDA_HOME=$cu
  export PATH=$CUDA_HOME/bin:$PATH
  export LD_LIBRARY_PATH=$PRELUDE_RUNTIME/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
  export LIBRARY_PATH=$PRELUDE_RUNTIME/lib:$CUDA_HOME/lib:${LIBRARY_PATH:-}
fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export PYTHONPATH=$ROOT:$PRELUDE_RUNTIME/media:$PRELUDE_SGLANG_SRC:${PYTHONPATH:-}
umask 077
