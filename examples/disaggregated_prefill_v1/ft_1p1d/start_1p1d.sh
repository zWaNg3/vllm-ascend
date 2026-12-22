#!/usr/bin/env bash
# =============================================================================
# 1P1D + FT 一键拉起入口
#
#   P 节点：  ./start_1p1d.sh --role prefill
#   D 节点0： ./start_1p1d.sh --role decode
#   D 节点1： ./start_1p1d.sh --role decode
#   任意节点： ./start_1p1d.sh --role proxy
#
# 每个节点只需要设置自己的 LOCAL_IP / NIC_NAME；其余参数在 ft_config.sh，
# 或者用同名环境变量覆盖。
# =============================================================================
set -euo pipefail

FT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ROLE="${ROLE:-all}"
MODEL_PROFILE_ARG=""
DRY_RUN=0
SKIP_PREFLIGHT=0
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-3600}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"
START_PROXY="${START_PROXY:-1}"

usage() {
  cat <<'EOF'
用法: start_1p1d.sh [选项]

  --role all|prefill|decode|proxy  本节点要拉起的组件（默认 all：按 IP 自动判断）
  --profile dsv4_pro|dsv4_flash   模型档位（默认 dsv4_pro，等价于 MODEL_PROFILE=...）
  --dry-run                        只打印部署计划，不启动
  --skip-preflight                 跳过 ft_preflight.py 静态校验
  -h, --help                       显示本帮助

常用环境变量（详见 ft_config.sh）:
  MODEL_PATH=/data/models/dsv4-pro   模型路径（必填）
  NIC_NAME=eth0  LOCAL_IP=10.0.0.11  本节点网卡与 IP
  P_NODE_IP / D_NODE0_IP / D_NODE1_IP  三个节点的 IP
EOF
}

while (($#)); do
  case "$1" in
    --role) [[ $# -ge 2 ]] || { echo "--role 需要参数" >&2; exit 1; }; ROLE=$2; shift 2 ;;
    --profile) [[ $# -ge 2 ]] || { echo "--profile 需要参数" >&2; exit 1; }; MODEL_PROFILE_ARG=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; echo "[start] 未知参数: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "$MODEL_PROFILE_ARG" ]]; then
  export MODEL_PROFILE="$MODEL_PROFILE_ARG"
fi

# shellcheck source=ft_config.sh
source "$FT_DIR/ft_config.sh"

case "$ROLE" in
  all | prefill | decode | proxy) ;;
  *) echo "[start] 非法 --role: $ROLE" >&2; exit 1 ;;
esac

# 本节点是否负责 P / D
is_prefill_node=0
is_decode_node=0
[[ "$ROLE" == "prefill" || ( "$ROLE" == "all" && -n "$P_NODE_IP" && "$LOCAL_IP" == "$P_NODE_IP" ) ]] && is_prefill_node=1
[[ "$ROLE" == "decode" || ( "$ROLE" == "all" && -n "$D_NODE_INDEX" ) ]] && is_decode_node=1
do_proxy=0
[[ "$ROLE" == "proxy" ]] && do_proxy=1
[[ "$ROLE" == "all" && "$START_PROXY" == "1" ]] && do_proxy=1

device_list() { # <first_index> <count>
  local first=$1 count=$2 out="" i
  for ((i = 0; i < count; i++)); do
    [[ -n "$out" ]] && out+=","
    out+="$((first + i))"
  done
  printf '%s' "$out"
}

print_plan() {
  local p_dev d_dev
  p_dev="$(device_list 0 "$((P_DP_SIZE * P_TP_SIZE * P_PCP_SIZE * P_PP_SIZE))")"
  d_dev=""
  if ((is_decode_node)); then
    d_dev="rank ${D_DP_RANK_START}..$((D_DP_RANK_START + D_DP_SIZE_LOCAL - 1)), NPU ${D_DEVICE_OFFSET}..$((D_DEVICE_OFFSET + D_DP_SIZE_LOCAL * D_TP_SIZE - 1))"
  fi
  cat <<EOF
[start] 部署计划（LOCAL_IP=$LOCAL_IP, NIC=$NIC_NAME）
  档位    : $MODEL_PROFILE
  模型    : $MODEL_PATH (served-model-name=$SERVED_MODEL_NAME)
  Prefill : DP${P_DP_SIZE} x TP${P_TP_SIZE} x PP${P_PP_SIZE} x PCP${P_PCP_SIZE}, port ${P_HTTP_PORT}..$((P_HTTP_PORT + P_DP_SIZE - 1)), kv_port $P_KV_PORT, NPU $p_dev  [${is_prefill_node}]
  Decode  : DP${D_DP_SIZE} x TP${D_TP_SIZE} (双机), port ${D_HTTP_PORT_BASE}+rank, dp-rpc $D_DP_RPC_PORT, kv_port $D_KV_PORT
            本节点 $d_dev  [${is_decode_node}]
  FT      : enable=${D_ENABLE_FT}, redundant_experts=${D_EPLB_NUM_REDUNDANT_EXPERTS}, cpu_timeout=${D_CPU_DISTRIBUTED_TIMEOUT_SECONDS}s,
            engine_recovery_timeout=${D_ENGINE_RECOVERY_TIMEOUT_SEC}s, npu_op_timeout=${D_NPU_OP_TIMEOUT_SECONDS}s
  Proxy   : 0.0.0.0:$PROXY_PORT  [${do_proxy}]
EOF
}

run_preflight() {
  ((SKIP_PREFLIGHT)) && { echo "[start] 已跳过 preflight"; return 0; }
  "$PYTHON_BIN" "$FT_DIR/ft_preflight.py" \
    --model-path "$MODEL_PATH" \
    --dp-size "$D_DP_SIZE" \
    --tp-size "$D_TP_SIZE" \
    --pcp-size "$D_PCP_SIZE" \
    --num-redundant-experts "$D_EPLB_NUM_REDUNDANT_EXPERTS" \
    --max-num-batched-tokens "$D_MAX_NUM_BATCHED_TOKENS" \
    --p-dp-size "$P_DP_SIZE" \
    --p-tp-size "$P_TP_SIZE" \
    --p-pcp-size "$P_PCP_SIZE" \
    --p-pp-size "$P_PP_SIZE" \
    --npu-mem-gb "${NPU_MEM_GB:-128}"
}

wait_ready() { # <host> <port> <name>
  local host=$1 port=$2 name=$3 deadline=$((SECONDS + STARTUP_TIMEOUT))
  echo "[start] 等待 $name http://$host:$port/health ..."
  while ((SECONDS < deadline)); do
    if curl -sf -m 3 "http://$host:$port/health" >/dev/null 2>&1; then
      echo "[start] $name 就绪"
      return 0
    fi
    sleep "$HEALTH_INTERVAL"
  done
  echo "[start] 等待 $name 超时（${STARTUP_TIMEOUT}s），请查看 $LOG_DIR" >&2
  return 1
}

mkdir -p "$LOG_DIR"
print_plan

if ((DRY_RUN)); then
  echo "[start] dry-run，未启动任何进程"
  exit 0
fi

pids=()
cleanup() {
  local pid
  for pid in "${pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------- Prefill ----
if ((is_prefill_node)); then
  ft_validate_config prefill
  p_cards_per_rank=$((P_TP_SIZE * P_PCP_SIZE * P_PP_SIZE))
  for ((i = 0; i < P_DP_SIZE; i++)); do
    devices="$(device_list $((i * p_cards_per_rank)) "$p_cards_per_rank")"
    port="$(ft_prefill_port_of_rank "$i")"
    echo "[start] 拉起 Prefill rank=$i devices=$devices port=$port（日志 $LOG_DIR/prefill_rank${i}.log）"
    setsid nohup bash "$FT_DIR/run_prefill.sh" "$i" "$devices" "$port" \
      >"$LOG_DIR/prefill_rank${i}.launch.log" 2>&1 &
    pids+=("$!")
  done
fi

# ----------------------------------------------------------------- Decode ----
if ((is_decode_node)); then
  ft_validate_config decode
  run_preflight
  for ((i = 0; i < D_DP_SIZE_LOCAL; i++)); do
    rank=$((D_DP_RANK_START + i))
    dev_first=$((D_DEVICE_OFFSET + i * D_TP_SIZE))
    devices="$(device_list "$dev_first" "$D_TP_SIZE")"
    port=$((D_HTTP_PORT_BASE + rank))
    setsid nohup bash "$FT_DIR/run_decode_rank.sh" "$rank" "$devices" "$port" \
      >"$LOG_DIR/decode_rank${rank}.launch.log" 2>&1 &
    pids+=("$!")
    echo "[start] decode rank=$rank devices=$devices port=$port pid=${pids[-1]}"
  done
fi

# ------------------------------------------------------------------ Proxy ----
if ((do_proxy)); then
  ft_validate_config proxy
  prefiller_hosts=()
  prefiller_ports=()
  for ((r = 0; r < P_DP_SIZE; r++)); do
    prefiller_hosts+=("$P_NODE_IP")
    prefiller_ports+=("$(ft_prefill_port_of_rank "$r")")
  done
  decoder_hosts=()
  decoder_ports=()
  for ((r = 0; r < D_DP_SIZE; r++)); do
    decoder_hosts+=("$(ft_decode_host_of_rank "$r")")
    decoder_ports+=("$(ft_decode_port_of_rank "$r")")
  done
  proxy_cmd=(
    "$PYTHON_BIN" "$PROXY_SCRIPT"
    --host 0.0.0.0
    --port "$PROXY_PORT"
    --prefiller-hosts "${prefiller_hosts[@]}"
    --prefiller-ports "${prefiller_ports[@]}"
    --decoder-hosts "${decoder_hosts[@]}"
    --decoder-ports "${decoder_ports[@]}"
  )
  echo "[start] proxy 命令: ${proxy_cmd[*]}"
fi

# --------------------------------------------------------------- 就绪等待 ----
if ((is_prefill_node)); then
  for ((i = 0; i < P_DP_SIZE; i++)); do
    wait_ready 127.0.0.1 "$(ft_prefill_port_of_rank "$i")" "prefill rank $i"
  done
fi
if ((is_decode_node)); then
  for ((i = 0; i < D_DP_SIZE_LOCAL; i++)); do
    rank=$((D_DP_RANK_START + i))
    wait_ready 127.0.0.1 "$((D_HTTP_PORT_BASE + rank))" "decode rank $rank"
  done
  if [[ "$D_ENABLE_FT" == "1" ]]; then
    if grep -l "scale_down will be rejected" "$LOG_DIR"/decode_rank*.log >/dev/null 2>&1; then
      echo "[start] 警告：日志里出现 'scale_down will be rejected at recovery time'，" >&2
      echo "[start]       说明有可达 batch 没走 MC2，缩容会在恢复时被拒。" >&2
      echo "[start]       降低 D_MAX_NUM_BATCHED_TOKENS，或设置 D_ENABLE_PREFILL_MC2=1 后重启。" >&2
    else
      echo "[start] FT 自检通过：未发现 scale_down 预检告警"
    fi
  fi
fi

if ((do_proxy)); then
  # proxy 需要全部端点就绪后再启动
  for ((r = 0; r < P_DP_SIZE; r++)); do
    wait_ready "$P_NODE_IP" "$(ft_prefill_port_of_rank "$r")" "prefill rank $r(远端)"
  done
  for ((r = 0; r < D_DP_SIZE; r++)); do
    wait_ready "$(ft_decode_host_of_rank "$r")" "$(ft_decode_port_of_rank "$r")" "decode rank $r"
  done
  echo "[start] 启动 PD proxy（日志 $LOG_DIR/proxy.log）"
  exec > >(tee -a "$LOG_DIR/proxy.log") 2>&1
  exec "${proxy_cmd[@]}"
fi

echo "[start] 本节点组件已启动，Ctrl-C 结束"
wait
