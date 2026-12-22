#!/usr/bin/env bash
# Prefill 单机实例。由 start_1p1d.sh --role prefill 调用。
# 位置参数：$1 dp_rank  $2 visible_devices  $3 http_port
# P_DP_SIZE=1（dsv4_pro）时就是一个进程；P_DP_SIZE>1（dsv4_flash 官网 DP2）时每个 rank
# 一个进程 + 一个 api-server，proxy 侧登记全部端点。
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

ft_validate_config prefill
ft_export_prefill_env
export ASCEND_RT_VISIBLE_DEVICES="$visible_devices"

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/prefill_rank${dp_rank}.log"

cmd=(
  "$VLLM_BIN" serve "$MODEL_PATH"
  --host 0.0.0.0
  --port "$http_port"
  --served-model-name "$SERVED_MODEL_NAME"
  --tensor-parallel-size "$P_TP_SIZE"
  --pipeline-parallel-size "$P_PP_SIZE"
  --prefill-context-parallel-size "$P_PCP_SIZE"
  --decode-context-parallel-size 1
  --data-parallel-size "$P_DP_SIZE"
  --enable-expert-parallel
  --seed 1024
  --max-model-len "$P_MAX_MODEL_LEN"
  --max-num-batched-tokens "$P_MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$P_MAX_NUM_SEQS"
  --gpu-memory-utilization "$P_GPU_MEMORY_UTILIZATION"
  --enable-chunked-prefill
  --no-disable-hybrid-kv-cache-manager
  --enable-prefix-caching
  --enforce-eager
)

if ((P_DP_SIZE > 1)); then
  # 官网 P 用 launch_online_dp.py：每个 rank 显式给 rank + DP master 地址。
  # vLLM 0.34 里显式 --data-parallel-rank 会隐式打开 external LB，
  # 并要求 --data-parallel-size-local 为 1 或不传。
  cmd+=(
    --data-parallel-rank "$dp_rank"
    --data-parallel-address "$P_DP_MASTER_IP"
    --data-parallel-rpc-port "$P_DP_RPC_PORT"
  )
fi

mapfile -t model_args < <(ft_model_args)
cmd+=("${model_args[@]}")

# P 侧默认带 DSpark（官网 A3 1P1D 两个模型都用 num_speculative_tokens=5）；置空 P_SPEC_CONFIG 即可关闭。
if [[ -n "$P_SPEC_CONFIG" ]]; then
  cmd+=(--speculative-config "$P_SPEC_CONFIG")
fi

cmd+=(--additional-config "$(ft_prefill_additional_config)")
cmd+=(--kv-transfer-config "$(ft_kv_transfer_config producer "$P_KV_PORT")")

echo "===== $(date '+%F %T') prefill rank=$dp_rank port=$http_port DP=$P_DP_SIZE TP=$P_TP_SIZE PP=$P_PP_SIZE PCP=$P_PCP_SIZE ====="
printf '%q ' "${cmd[@]}"
printf '\n'
exec > >(tee -a "$log_file") 2>&1
exec "${cmd[@]}"
