#!/usr/bin/env bash
# =============================================================================
# 1P1D + FT(retry / scale_down) 统一配置
# 目标版本：vllm-ascend 0.34（分支 ascend_main_1214）+ vLLM 0.34
# 拓扑：P 单机（16 卡）；D 双机（32 卡）。具体并行度由 MODEL_PROFILE 档位决定：
#   dsv4_pro   -> P = TP2 x PCP8，D = DP16 x TP2（每机 8 个 rank，各 2 卡）
#   dsv4_flash -> P = TP2 x PCP8，D = DP32 x TP1（每机 16 个 rank，各 1 卡）
#
# 所有节点用同一份配置；每台机器只需要给出自己的 LOCAL_IP / NIC_NAME，
# 然后执行 ./start_1p1d.sh --role prefill|decode|proxy --profile dsv4_pro|dsv4_flash
#
# 标量都可以用同名环境变量覆盖，例如：
#   MODEL_PATH=/data/dsv4-pro NIC_NAME=eth0 LOCAL_IP=10.0.0.11 ./start_1p1d.sh --role decode
# =============================================================================
set -euo pipefail

FT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_BIN="${VLLM_BIN:-vllm}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PROXY_SCRIPT="${PROXY_SCRIPT:-$FT_DIR/../load_balance_proxy_server_example.py}"
LOG_DIR="${LOG_DIR:-$FT_DIR/logs}"

# -----------------------------------------------------------------------------
# 1. 模型档位（MODEL_PROFILE）
# -----------------------------------------------------------------------------
# 用 MODEL_PROFILE 环境变量或 ./start_1p1d.sh --profile 选择模型档位：
#   dsv4_pro    DeepSeek-V4-Pro（默认；官网 A3 1P1D 用 w4a8/ascend 权重）
#   dsv4_flash  DeepSeek-V4-Flash（官网 A3 1P1D 用 w8a8/ascend 权重）
# 档位只决定"默认值"；任何一项都可以被同名环境变量覆盖。
MODEL_PROFILE="${MODEL_PROFILE:-dsv4_pro}"

case "$MODEL_PROFILE" in
  dsv4_pro)
    # 官网 A3 1P1D：P = TP2 x PCP8（跨机时再加 PP2），D = DP16 x TP2
    PROF_MODEL_PATH=/path/to/DeepSeek-V4-Pro-0813-w4a8
    PROF_MAX_MODEL_LEN=150000
    PROF_P_DP=1
    PROF_P_TP=2
    PROF_P_PCP=8
    PROF_P_PP=1
    PROF_P_MNBT=4096
    PROF_P_SEQS=8
    PROF_P_MLEN=65536
    PROF_P_GMU=0.92
    PROF_P_BUFFSIZE=1024
    PROF_P_ADDITIONAL_CONFIG='{"enable_cpu_binding":true,"enable_flashcomm1":true,"enable_fused_mc2":1}'
    PROF_D_DP=16
    PROF_D_TP=2
    PROF_D_MNBT=180
    PROF_D_SEQS=30
    PROF_D_GMU=0.95
    PROF_D_BUFFSIZE=1800
    PROF_KV_CONNECTOR=MooncakeConnectorV2
    ;;
  dsv4_flash)
    # 官网 A3 1P1D：P = DP2 x TP1 x PCP8（单机 16 卡），D = DP16 x TP1（单机）。
    # P 按官网原样（两个 DP rank，各 TP1 x PCP8 = 8 卡）；D 保持双机：DP32 x TP1
    # （每机 16 个 rank、各 1 卡），EP size 仍是 32，与 Pro 档位的 EP 一致，
    # 冗余专家 64 的整除关系不变。
    PROF_MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8
    PROF_MAX_MODEL_LEN=512000
    PROF_P_DP=2
    PROF_P_TP=1
    PROF_P_PCP=8
    PROF_P_PP=1
    PROF_P_MNBT=16384
    PROF_P_SEQS=16
    PROF_P_MLEN=512000
    PROF_P_GMU=0.94
    PROF_P_BUFFSIZE=1800
    PROF_P_ADDITIONAL_CONFIG='{"enable_cpu_binding":true,"enable_fused_mc2":1}'
    PROF_D_DP=32
    PROF_D_TP=1
    PROF_D_MNBT=480
    PROF_D_SEQS=60
    PROF_D_GMU=0.95
    PROF_D_BUFFSIZE=2400
    PROF_KV_CONNECTOR=MooncakeHybridConnector
    ;;
  *)
    echo "[ft_config] 未知 MODEL_PROFILE: $MODEL_PROFILE（可选 dsv4_pro | dsv4_flash）" >&2
    exit 1
    ;;
esac

MODEL_PATH="${MODEL_PATH:-$PROF_MODEL_PATH}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$PROF_MAX_MODEL_LEN}"

# -----------------------------------------------------------------------------
# 2. 网络
# -----------------------------------------------------------------------------
NIC_NAME="${NIC_NAME:-}"
LOCAL_IP="${LOCAL_IP:-}"
if [[ -z "$LOCAL_IP" ]]; then
  LOCAL_IP="$(ip -o -4 route get 1.1.1.1 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}')"
fi
if [[ -z "$LOCAL_IP" || "$LOCAL_IP" == "0.0.0.0" ]]; then
  echo "[ft_config] 无法自动探测 LOCAL_IP，请显式设置，例如 LOCAL_IP=10.0.0.11" >&2
  exit 1
fi

# 三个节点的 IP：P 一台、D 两台。proxy 用它们拼端点，D 侧用它们判断本机负责哪些 rank。
P_NODE_IP="${P_NODE_IP:-}"
D_NODE0_IP="${D_NODE0_IP:-}"
D_NODE1_IP="${D_NODE1_IP:-}"
D_NODE_IPS=()
[[ -n "$D_NODE0_IP" ]] && D_NODE_IPS+=("$D_NODE0_IP")
[[ -n "$D_NODE1_IP" ]] && D_NODE_IPS+=("$D_NODE1_IP")

# -----------------------------------------------------------------------------
# 3. 拓扑
# -----------------------------------------------------------------------------
# P：单机 16 卡。dsv4_pro 默认 DP1 x TP2 x PCP8（官网 A3 1P1D 的 P 去掉跨机 PP2）；
# dsv4_flash 默认 DP2 x TP1 x PCP8（官网原样，每个 DP rank 一个进程 + 一个端口）。
# 目标是"A3 单机一定能拉起来"：preflight 报告权重放不下时，
# 先加 PP（P_PP_SIZE=2，同时把 PCP 降到 4）或加 P_DP_SIZE，再考虑 TP16。
P_DP_SIZE="${P_DP_SIZE:-$PROF_P_DP}"
P_TP_SIZE="${P_TP_SIZE:-$PROF_P_TP}"
P_PCP_SIZE="${P_PCP_SIZE:-$PROF_P_PCP}"
P_PP_SIZE="${P_PP_SIZE:-$PROF_P_PP}"

# D：双机 32 卡；每个 rank 占 D_TP_SIZE 张卡，每台机器 D_DP_SIZE / D_NODE_COUNT 个 rank
D_DP_SIZE="${D_DP_SIZE:-$PROF_D_DP}"
D_TP_SIZE="${D_TP_SIZE:-$PROF_D_TP}"
D_PCP_SIZE=1
D_NODE_COUNT="${D_NODE_COUNT:-2}"
NPU_PER_NODE="${NPU_PER_NODE:-16}"
D_DEVICE_OFFSET="${D_DEVICE_OFFSET:-0}"

# 本节点在 D 集群中的序号（0 = D_NODE0_IP，1 = D_NODE1_IP）；留空自动判断
D_NODE_INDEX="${D_NODE_INDEX:-}"
if [[ -z "$D_NODE_INDEX" && ${#D_NODE_IPS[@]} -gt 0 ]]; then
  for i in "${!D_NODE_IPS[@]}"; do
    if [[ "${D_NODE_IPS[$i]}" == "$LOCAL_IP" ]]; then D_NODE_INDEX=$i; fi
  done
fi

D_DP_SIZE_LOCAL=0
D_DP_RANK_START=0
if [[ -n "$D_NODE_INDEX" ]]; then
  D_DP_SIZE_LOCAL=$((D_DP_SIZE / D_NODE_COUNT))
  D_DP_RANK_START=$((D_NODE_INDEX * D_DP_SIZE_LOCAL))
fi
# P 侧 DP>1 时同样需要统一的 DP 协调地址（P 单机，取 P_NODE_IP / 本机 IP）
P_DP_MASTER_IP="${P_DP_MASTER_IP:-${P_NODE_IP:-$LOCAL_IP}}"
# DP 协调地址取 rank0 所在节点；external LB 下所有 rank 必须用同一个地址
D_DP_MASTER_IP="${D_DP_MASTER_IP:-${D_NODE0_IP:-$LOCAL_IP}}"

# -----------------------------------------------------------------------------
# 4. 端口
# -----------------------------------------------------------------------------
# P 侧 DP>1 时每个 rank 一个 api-server：rank r 用 P_HTTP_PORT + r
P_HTTP_PORT="${P_HTTP_PORT:-8000}"
P_KV_PORT="${P_KV_PORT:-30000}"
P_DP_RPC_PORT="${P_DP_RPC_PORT:-12321}"
# D 的 global rank r 使用 D_HTTP_PORT_BASE + r
D_HTTP_PORT_BASE="${D_HTTP_PORT_BASE:-8000}"
D_DP_RPC_PORT="${D_DP_RPC_PORT:-12321}"
D_KV_PORT="${D_KV_PORT:-30100}"
PROXY_PORT="${PROXY_PORT:-1999}"

# -----------------------------------------------------------------------------
# 5. D 侧运行参数
# -----------------------------------------------------------------------------
D_MAX_NUM_BATCHED_TOKENS="${D_MAX_NUM_BATCHED_TOKENS:-$PROF_D_MNBT}"
D_MAX_NUM_SEQS="${D_MAX_NUM_SEQS:-$PROF_D_SEQS}"
D_GPU_MEMORY_UTILIZATION="${D_GPU_MEMORY_UTILIZATION:-$PROF_D_GMU}"
D_MAX_MODEL_LEN="${D_MAX_MODEL_LEN:-$MAX_MODEL_LEN}"
# dsv4_pro 档位的 P 侧默认取保守值，优先保证 A3 单机拉起；拉起来之后再往上调
P_MAX_NUM_BATCHED_TOKENS="${P_MAX_NUM_BATCHED_TOKENS:-$PROF_P_MNBT}"
P_MAX_NUM_SEQS="${P_MAX_NUM_SEQS:-$PROF_P_SEQS}"
P_MAX_MODEL_LEN="${P_MAX_MODEL_LEN:-$PROF_P_MLEN}"
P_GPU_MEMORY_UTILIZATION="${P_GPU_MEMORY_UTILIZATION:-$PROF_P_GMU}"
# PP>1 时需要显式分层（官网 A3 示例用 "32,29"）；留空则交给 vLLM 自动切
P_PP_LAYER_PARTITION="${P_PP_LAYER_PARTITION:-}"
# 整份 additional-config 覆盖（留空则按档位 / 下方逻辑拼装）
P_ADDITIONAL_CONFIG="${P_ADDITIONAL_CONFIG:-$PROF_P_ADDITIONAL_CONFIG}"
D_ADDITIONAL_CONFIG="${D_ADDITIONAL_CONFIG:-}"
# KV 连接器：dsv4_pro 用 MooncakeConnectorV2，dsv4_flash 用 MooncakeHybridConnector
KV_CONNECTOR="${KV_CONNECTOR:-$PROF_KV_CONNECTOR}"

# 投机解码（DSpark）。FT 节点默认关闭：scale_down 要求 drafter 也注册 EPLB，
# 且失败不可回退（engine 变 dead，需要整体重建）。确认可用后再打开。
D_ENABLE_SPEC="${D_ENABLE_SPEC:-0}"
D_SPEC_CONFIG="${D_SPEC_CONFIG:-{\"num_speculative_tokens\":5,\"method\":\"dspark\"}}"
P_SPEC_CONFIG="${P_SPEC_CONFIG:-{\"num_speculative_tokens\":5,\"method\":\"dspark\",\"enforce_eager\":true}}"

# -----------------------------------------------------------------------------
# 6. FT（仅 D 侧）
# -----------------------------------------------------------------------------
D_ENABLE_FT="${D_ENABLE_FT:-1}"
# Gloo DP 控制面超时：越小故障发现越快，但可能误判长尾（xlsx 提示有概率导致推理超时）
D_CPU_DISTRIBUTED_TIMEOUT_SECONDS="${D_CPU_DISTRIBUTED_TIMEOUT_SECONDS:-15}"
# 恢复等待超时：超节点硬件超时代答默认 23s，恢复指令会等到代答结束才继续
D_ENGINE_RECOVERY_TIMEOUT_SEC="${D_ENGINE_RECOVERY_TIMEOUT_SEC:-320}"
# NPU 算子超时上限（additional-config.npu_op_timeout_seconds）。
# 它同时决定 HCCL_EXEC_TIMEOUT = N、HCCL_EVENT_TIMEOUT = N+1 以及 set_op_timeout_ms。
D_NPU_OP_TIMEOUT_SECONDS="${D_NPU_OP_TIMEOUT_SECONDS:-60}"

# EPLB：scale_down 靠冗余专家补位，必须 > 0
D_ENABLE_EPLB="${D_ENABLE_EPLB:-1}"
D_EPLB_NUM_REDUNDANT_EXPERTS="${D_EPLB_NUM_REDUNDANT_EXPERTS:-64}"

# 容量口径：MC2 容量默认由 cudagraph capture size 推导；只有置 1 才按
# max_num_batched_tokens 推导。若启动日志出现 "scale_down will be rejected"，
# 先降 D_MAX_NUM_BATCHED_TOKENS，仍不行再打开这个开关。
D_ENABLE_PREFILL_MC2="${D_ENABLE_PREFILL_MC2:-0}"

# -----------------------------------------------------------------------------
# 7. 校验
# -----------------------------------------------------------------------------
ft_die() { echo "[ft_config] $*" >&2; exit 1; }

ft_validate_config() {
  local role="${1:-all}"
  [[ "$MODEL_PATH" != /path/to/* ]] || ft_die "请先设置 MODEL_PATH（当前还是占位路径）"
  [[ -d "$MODEL_PATH" ]] || ft_die "MODEL_PATH 不存在：$MODEL_PATH"
  [[ -n "$NIC_NAME" ]] || ft_die "请设置 NIC_NAME（承载 LOCAL_IP 的网卡名）"

  if ((P_DP_SIZE * P_TP_SIZE * P_PCP_SIZE * P_PP_SIZE > NPU_PER_NODE)); then
    ft_die "P 需要 $((P_DP_SIZE * P_TP_SIZE * P_PCP_SIZE * P_PP_SIZE)) 张卡（DP$P_DP_SIZE x TP$P_TP_SIZE x PCP$P_PCP_SIZE x PP$P_PP_SIZE），超过单节点 $NPU_PER_NODE 张"
  fi

  if [[ "$role" == "decode" || "$role" == "proxy" || "$role" == "all" ]]; then
    ((${#D_NODE_IPS[@]} == D_NODE_COUNT)) \
      || ft_die "D_NODE_COUNT=$D_NODE_COUNT 需要 $D_NODE_COUNT 个 D 节点 IP（当前 ${#D_NODE_IPS[@]} 个）：D_NODE0_IP / D_NODE1_IP"
    ((D_DP_SIZE % D_NODE_COUNT == 0)) || ft_die "D_DP_SIZE 必须能被 D_NODE_COUNT 整除"
    ((D_DP_SIZE_LOCAL * D_TP_SIZE <= NPU_PER_NODE))       || ft_die "本节点需要 $((D_DP_SIZE_LOCAL * D_TP_SIZE)) 张卡，超过 $NPU_PER_NODE 张"
  fi

  if [[ "$role" == "decode" ]]; then
    [[ -n "$D_NODE_INDEX" ]] || ft_die "本机 LOCAL_IP=$LOCAL_IP 不在 D_NODE0_IP/D_NODE1_IP 中，请设置 D_NODE_INDEX"
    if [[ "$D_ENABLE_FT" == "1" ]]; then
      ((D_DP_SIZE > 1)) || ft_die "FT 需要 external LB，DP 必须 > 1"
      ((D_PCP_SIZE == 1)) || ft_die "FT 不支持 PCP，Decode 必须保持 prefill_context_parallel_size=1"
      ((D_EPLB_NUM_REDUNDANT_EXPERTS > 0)) || ft_die "scale_down 需要 num_redundant_experts > 0"
      ((D_NPU_OP_TIMEOUT_SECONDS >= 1)) || ft_die "npu_op_timeout_seconds 必须 >= 1"
    fi
  fi

  if [[ "$role" == "proxy" || "$role" == "all" ]]; then
    [[ -n "$P_NODE_IP" ]] || ft_die "请设置 P_NODE_IP"
    [[ -f "$PROXY_SCRIPT" ]] || ft_die "找不到 PD proxy：$PROXY_SCRIPT"
  fi
}

# -----------------------------------------------------------------------------
# 8. 环境变量
# -----------------------------------------------------------------------------
ft_export_common_env() {
  export HCCL_IF_IP="$LOCAL_IP"
  export GLOO_SOCKET_IFNAME="$NIC_NAME"
  export TP_SOCKET_IFNAME="$NIC_NAME"
  export HCCL_SOCKET_IFNAME="$NIC_NAME"
  # Mooncake 侧信道地址来自 get_ip()，必须与 LOCAL_IP 一致
  export VLLM_HOST_IP="${VLLM_HOST_IP:-$LOCAL_IP}"
  export VLLM_USE_V2_MODEL_RUNNER=1
  export HCCL_OP_EXPANSION_MODE="AIV"
  export HCCL_CONNECT_TIMEOUT=1200
  export VLLM_RPC_TIMEOUT=3600000
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
  export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  # 容器里的 http 代理会劫持内网请求
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true
}

ft_export_prefill_env() {
  ft_export_common_env
  export HCCL_BUFFSIZE="${P_HCCL_BUFFSIZE:-$PROF_P_BUFFSIZE}"
  export HCCL_EXEC_TIMEOUT="${P_HCCL_EXEC_TIMEOUT:-3600}"
  # P 侧不开 FT，task queue 保持开启
  export TASK_QUEUE_ENABLE=1
  if [[ -n "$P_PP_LAYER_PARTITION" ]]; then
    export VLLM_PP_LAYER_PARTITION="$P_PP_LAYER_PARTITION"
  fi
}

ft_export_decode_env() {
  ft_export_common_env
  export HCCL_BUFFSIZE="${D_HCCL_BUFFSIZE:-$PROF_D_BUFFSIZE}"
  if [[ "$D_ENABLE_FT" == "1" ]]; then
    # 以下三项由 NPUPlatform.apply_fault_tolerance_comm_settings 在 worker 初始化时
    # 强制设置（platform.py:629-659），这里显式导出只是避免覆盖告警：
    #   TASK_QUEUE_ENABLE=0                任务队列会让异常后的 device 操作卡死
    #   TORCH_HCCL_ASYNC_ERROR_HANDLING=0  TP>1 时看门狗会直接杀进程
    #   HCCL_EXEC_TIMEOUT / HCCL_EVENT_TIMEOUT 由 npu_op_timeout_seconds 派生，
    #   所以这里不要导出 3600，否则会被覆盖并打印告警。
    export TASK_QUEUE_ENABLE=0
    export TORCH_HCCL_ASYNC_ERROR_HANDLING=0
    unset HCCL_EXEC_TIMEOUT HCCL_EVENT_TIMEOUT || true
  else
    export TASK_QUEUE_ENABLE=1
  fi
}

# -----------------------------------------------------------------------------
# 9. 参数拼装
# -----------------------------------------------------------------------------
ft_model_args() {
  printf '%s\n' \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --attention_config.indexer_kv_dtype int8 \
    --quantization ascend \
    --trust-remote-code \
    --block-size 32 \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}'
}

# kv_transfer_config <producer|consumer> <kv_port>
ft_kv_transfer_config() {
  printf '{"kv_connector":"%s","kv_role":"kv_%s","kv_port":%s,"kv_connector_extra_config":{"prefill":{"dp_size":%s,"tp_size":%s,"pp_size":%s,"pcp_size":%s},"decode":{"dp_size":%s,"tp_size":%s,"pp_size":1,"pcp_size":%s}}}' \
    "$KV_CONNECTOR" "$1" "$2" "$P_DP_SIZE" "$P_TP_SIZE" "$P_PP_SIZE" "$P_PCP_SIZE" "$D_DP_SIZE" "$D_TP_SIZE" "$D_PCP_SIZE"
}

ft_prefill_additional_config() {
  printf '%s' "$P_ADDITIONAL_CONFIG"
}

ft_decode_additional_config() {
  if [[ -n "$D_ADDITIONAL_CONFIG" ]]; then
    printf '%s' "$D_ADDITIONAL_CONFIG"
    return
  fi
  local base
  base="$(printf '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"npu_op_timeout_seconds":%s' "$D_NPU_OP_TIMEOUT_SECONDS")"
  if [[ "$D_ENABLE_PREFILL_MC2" == "1" ]]; then
    printf '%s' "$base"',"enable_prefill_mc2":true}'
  else
    printf '%s' "$base"}"
  fi
}

# D 侧 rank r 落在哪台机器、哪个端口（proxy / ft_ctl 用）
ft_decode_host_of_rank() {
  local rank=$1 idx
  idx=$((rank / (D_DP_SIZE / D_NODE_COUNT)))
  printf '%s' "${D_NODE_IPS[$idx]}"
}

ft_decode_port_of_rank() {
  printf '%s' "$((D_HTTP_PORT_BASE + $1))"
}

# P 侧 rank r 的 api-server 端口（DP=1 时就是 P_HTTP_PORT）
ft_prefill_port_of_rank() {
  printf '%s' "$((P_HTTP_PORT + $1))"
}
