#!/usr/bin/env bash
# Generate one arm on one task, with the arguments of the runs behind results/.
#
# Usage: scripts/run_arm.sh <arm> <task> <dump_dir> [extra lm-eval arguments]
#        scripts/run_arm.sh --print <arm>      # show the model arguments; no GPU needed
#
#   arm       srsmc | chopcap | multprm | chopprm | rollout   (src/configs/arms.yaml)
#   task      math500, gsm8k, humaneval, mbpp, or a shard defined under tasks/
#   dump_dir  every particle is written to <dump_dir>/records.jsonl
#
# Environment:
#   ROLLOUT=R  rollout index 0..15 of the `rollout` arm (seed 1234 + R); default 0
#   PORT=N     accelerate main-process port, to run several jobs on one node
#
# One CUDA GPU; the PRM arms (multprm, chopprm) need two, see the README.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "${1:-}" = "--print" ]; then
  shift
  exec python "$ROOT/scripts/arm_args.py" "$@"
fi
if [ "$#" -lt 3 ]; then
  sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
fi

ARM=$1; TASK=$2; DUMP=$3; shift 3
ARGS="$(python "$ROOT/scripts/arm_args.py" "$ARM" --rollout "${ROLLOUT:-0}")"
mkdir -p "$DUMP"
DUMP="$(cd "$DUMP" && pwd)"

# HumanEval and MBPP are scored by executing the generated programs.
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export TORCHDYNAMO_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The HumanEval and MBPP shards include the task definitions that ship with lm-eval, and
# lm-eval resolves an include relative to the shard file. Link them in once.
LM_TASKS="$(python -c 'import lm_eval, pathlib; print(pathlib.Path(lm_eval.__file__).parent / "tasks")')"
for t in humaneval mbpp; do
  [ -e "$ROOT/tasks/code_shards/$t.yaml" ] || ln -s "$LM_TASKS/$t/$t.yaml" "$ROOT/tasks/code_shards/$t.yaml"
done

# eval_llada.py imports its sibling modules by bare name, so it runs from its own folder.
cd "$ROOT/src/dllm_chopthin"
exec accelerate launch --num_processes 1 ${PORT:+--main_process_port "$PORT"} eval_llada.py \
  --tasks "$TASK" --include_path "$ROOT/tasks" --seed 42 --confirm_run_unsafe_code \
  --model llada_dist \
  --model_args "${ARGS},dump_dir=${DUMP},show_speed=True" "$@"
