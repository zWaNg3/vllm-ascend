#!/usr/bin/env bash
# =============================================================================
# FT 编排器侧命令：查询状态、下发 retry / scale_down、等待恢复
#
#   ./ft_ctl.sh status
#   ./ft_ctl.sh retry
#   ./ft_ctl.sh scale_down --ranks 3
#   ./ft_ctl.sh scale_down --ranks 0 --dp-master-ip 10.0.0.12 --dp-store-port 12345
#   ./ft_ctl.sh wait-healthy --timeout 600
#
# 端口与 rank 分布来自 ft_config.sh；非 dsv4_pro 档位要加 --profile，例如：
#   ./ft_ctl.sh status --profile dsv4_flash
#
# 规则（vLLM 0.34）：
#   * 一轮恢复必须用同一个 request_id 发给每个幸存 engine；
#   * apply 立即返回 202，要轮询 status 直到全部 healthy；
#   * scale_down 的 removed_dp_ranks 用启动时的原始 rank 编号；
#   * 移除当前最低存活 rank（DP store master）时必须带 dp_master_ip / dp_store_port。
# =============================================================================
set -euo pipefail

FT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACTION="${1:-status}"
shift || true

RANKS=""
DP_MASTER_IP=""
DP_STORE_PORT=""
TIMEOUT=600
MODEL_PROFILE_ARG=""

while (($#)); do
  case "$1" in
    --ranks) RANKS=$2; shift 2 ;;
    --dp-master-ip) DP_MASTER_IP=$2; shift 2 ;;
    --dp-store-port) DP_STORE_PORT=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --profile) MODEL_PROFILE_ARG=$2; shift 2 ;;
    *) echo "[ft_ctl] 未知参数: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "$MODEL_PROFILE_ARG" ]]; then
  export MODEL_PROFILE="$MODEL_PROFILE_ARG"
fi

# shellcheck source=ft_config.sh
source "$FT_DIR/ft_config.sh"

endpoints=() # "rank host port"
for ((r = 0; r < D_DP_SIZE; r++)); do
  endpoints+=("$r $(ft_decode_host_of_rank "$r") $(ft_decode_port_of_rank "$r")")
done

fetch_status() { # <host> <port> -> JSON or empty
  curl -s -m 5 "http://$1:$2/v1/fault_tolerance/status" 2>/dev/null || true
}

new_request_id() {
  "$PYTHON_BIN" -c 'import uuid; print(uuid.uuid4())'
}

cmd_status() {
  local rank host port body
  for e in "${endpoints[@]}"; do
    read -r rank host port <<<"$e"
    body="$(fetch_status "$host" "$port")"
    if [[ -z "$body" ]]; then
      printf 'rank %-3s %s:%s  UNREACHABLE\n' "$rank" "$host" "$port"
    else
      printf 'rank %-3s %s:%s  %s\n' "$rank" "$host" "$port" "$body"
    fi
  done
}

alive_ranks() {
  local rank host port body
  for e in "${endpoints[@]}"; do
    read -r rank host port <<<"$e"
    body="$(fetch_status "$host" "$port")"
    [[ -n "$body" ]] && printf '%s ' "$rank"
  done
}

cmd_apply() { # <instruction> <params_json>
  local instruction=$1 params=$2 request_id body code rank host port
  request_id="$(new_request_id)"
  body="$(printf '{"instruction":"%s","params":%s,"request_id":"%s"}' "$instruction" "$params" "$request_id")"
  echo "[ft_ctl] request_id=$request_id instruction=$instruction params=$params"

  local alive
  alive="$(alive_ranks)"
  if [[ -z "$alive" ]]; then
    echo "[ft_ctl] 没有任何 D 端点可达，无法下发" >&2
    exit 1
  fi

  for e in "${endpoints[@]}"; do
    read -r rank host port <<<"$e"
    if [[ " $alive " != *" $rank "* ]]; then
      echo "[ft_ctl] rank $rank 不可达，跳过"
      continue
    fi
    code="$(curl -s -o /dev/null -w '%{http_code}' -m 10 -X POST \
      -H 'Content-Type: application/json' -d "$body" \
      "http://$host:$port/v1/fault_tolerance/apply" || true)"
    echo "[ft_ctl] rank $rank -> HTTP $code"
  done
  echo "[ft_ctl] 已下发，轮询 ./ft_ctl.sh status 直到全部 healthy"
}

cmd_wait_healthy() {
  local deadline=$((SECONDS + TIMEOUT)) rank host port body ok
  while ((SECONDS < deadline)); do
    ok=1
    for e in "${endpoints[@]}"; do
      read -r rank host port <<<"$e"
      body="$(fetch_status "$host" "$port")"
      if [[ -z "$body" ]]; then
        ok=0
        break
      fi
      if [[ "$body" != *'"status":"healthy"'* && "$body" != *'"status": "healthy"'* ]]; then
        ok=0
        break
      fi
    done
    if ((ok)); then
      echo "[ft_ctl] 所有可达 engine 均为 healthy"
      return 0
    fi
    sleep 5
  done
  echo "[ft_ctl] 等待 healthy 超时（${TIMEOUT}s）" >&2
  return 1
}

case "$ACTION" in
  status)
    cmd_status
    ;;
  retry)
    cmd_apply retry '{}'
    ;;
  scale_down)
    [[ -n "$RANKS" ]] || { echo "[ft_ctl] scale_down 需要 --ranks，例如 --ranks 3 或 --ranks 3,5" >&2; exit 1; }
    params="$(printf '{"removed_dp_ranks":[%s]' "$RANKS")"
    if [[ -n "$DP_MASTER_IP" || -n "$DP_STORE_PORT" ]]; then
      [[ -n "$DP_MASTER_IP" && -n "$DP_STORE_PORT" ]] \
        || { echo "[ft_ctl] dp_master_ip 与 dp_store_port 必须同时给" >&2; exit 1; }
      params="${params},\"dp_master_ip\":\"${DP_MASTER_IP}\",\"dp_store_port\":${DP_STORE_PORT}}"
    else
      params="${params}}"
    fi
    cmd_apply scale_down "$params"
    ;;
  wait-healthy)
    cmd_wait_healthy
    ;;
  *)
    echo "[ft_ctl] 未知动作: $ACTION（status|retry|scale_down|wait-healthy）" >&2
    exit 1
    ;;
esac
