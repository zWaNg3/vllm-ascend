#!/usr/bin/env bash
# Decode 单个 DP rank（external LB：一个进程 = 一个 api-server + 一个 engine）。
# 由 start_1p1d.sh --role decode 调用。
# 位置参数：$1 dp_rank  $2 visible_devices  $3 http_port
set -euo pipefail

FT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ft_config.sh
source "$FT_DIR/ft_config.sh"

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <dp_rank> <visible_devices> <http_port>" >&2
  exit 1
fi
dp_rank=$1
visible_devices=$2
http_port=$3

ft_validate_config decode
ft_export_decode_env
export ASCEND_RT_VISIBLE_DEVICES="$visible_devices"

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/decode_rank${dp_rank}.log"

cmd=(
  "$VLLM_BIN" serve "$MODEL_PATH"
  --host 0.0.0.0
  --port "$http_port"
  --served-model-name "$SERVED_MODEL_NAME"
  # --- DP：external LB，FT 硬要求 ---
  --data-parallel-size "$D_DP_SIZE"
  --data-parallel-rank "$dp_rank"
  --data-parallel-size-local 1
  --data-parallel-external-lb
  --api-server-count 1
  --data-parallel-address "$D_DP_MASTER_IP"
  --data-parallel-rpc-port "$D_DP_RPC_PORT"
  --tensor-parallel-size "$D_TP_SIZE"
  --prefill-context-parallel-size "$D_PCP_SIZE"
  --decode-context-parallel-size 1
  --enable-expert-parallel
  --seed 1024
  --max-model-len "$D_MAX_MODEL_LEN"
  --max-num-batched-tokens "$D_MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$D_MAX_NUM_SEQS"
  --gpu-memory-utilization "$D_GPU_MEMORY_UTILIZATION"
  --enable-chunked-prefill
  --no-disable-hybrid-kv-cache-manager
  --no-enable-prefix-caching
  --async-scheduling
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
)
mapfile -t model_args < <(ft_model_args)
cmd+=("${model_args[@]}")

if [[ "$D_ENABLE_SPEC" == "1" ]]; then
  cmd+=(--speculative-config "$D_SPEC_CONFIG")
fi

if [[ "$D_ENABLE_FT" == "1" ]]; then
  cmd+=(
    --enable-fault-tolerance
    --cpu-distributed-timeout-seconds "$D_CPU_DISTRIBUTED_TIMEOUT_SECONDS"
    --fault-tolerance-config "{\"engine_recovery_timeout_sec\":${D_ENGINE_RECOVERY_TIMEOUT_SEC}}"
  )
  if [[ "$D_ENABLE_EPLB" == "1" ]]; then
    cmd+=(
      --enable-eplb
      --eplb-config.num_redundant_experts "$D_EPLB_NUM_REDUNDANT_EXPERTS"
    )
  fi
fi

cmd+=(--additional-config "$(ft_decode_additional_config)")
cmd+=(--kv-transfer-config "$(ft_kv_transfer_config consumer "$D_KV_PORT")")

echo "===== $(date '+%F %T') decode rank=$dp_rank devices=$visible_devices port=$http_port ====="
printf '%q ' "${cmd[@]}"
printf '\n'
exec > >(tee -a "$log_file") 2>&1
exec "${cmd[@]}"
