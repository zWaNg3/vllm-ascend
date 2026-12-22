#!/usr/bin/env python3
"""1P1D + FT 拉起前的静态校验（只用标准库）。

覆盖 vllm-ascend 0.34 里 scale_down 的硬约束：
  * 冗余专家整除：显式给了 num_redundant_experts 时 vLLM 不会自动补齐，
    (num_routed_experts + num_redundant_experts) 必须能被 EP size 整除。
  * 缩容容量：移除 k 个 DP rank 后，幸存物理槽位必须仍然覆盖全部逻辑专家。
  * 权重布局：只支持 per-expert checkpoint（".experts.<id>."）。
  * 量化：reload 只实现 unquantized / W8A8 / W4A8(msModelSlim "ascend")。
  * MC2 容量：每个可达 batch 都必须走 MC2，单 rank 上限 512 token。
以及单节点能否放下权重：读每个 safetensors shard 的 header，把权重拆成稠密 / 专家两部分，
稠密按 TP x PP 切分、专家按 EP（DP x TP x PCP）切分，估算每卡占用。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

MC2_TOKENS_PER_RANK_LIMIT = 512
GIB = 1024**3
ROUTED_EXPERT_KEYS = (
    "n_routed_experts",
    "num_routed_experts",
    "num_experts",
    "moe_num_experts",
)
SUPPORTED_QUANT = {"ascend", "w8a8", "w4a8", "msmodelslim"}
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

# 权重占比阈值：超过 WARN 说明留给 KV / 激活的空间紧张，超过 ERROR 基本拉不起来。
WEIGHT_RATIO_WARN = 0.55
WEIGHT_RATIO_ERROR = 0.80

P_TIGHT_TIP = (
    "先加 PP（P_PP_SIZE=2 同时把 P_PCP_SIZE 降到 4）或加 P_DP_SIZE"
    "（专家权重按 DP x TP x PCP 切分）；仍不够再 P_TP_SIZE=16 P_PCP_SIZE=1"
    "（MLA 的 KV latent 不按 TP 切分，需同时调小 P_MAX_MODEL_LEN / P_MAX_NUM_SEQS）"
)
D_TIGHT_TIP = (
    "D 侧只能改拓扑（加 D_TP_SIZE 或减 D_DP_SIZE），那会改变 EP size 与冗余专家整除关系，"
    "改完必须重跑本校验"
)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_routed_experts(cfg: dict) -> int | None:
    for key in ROUTED_EXPERT_KEYS:
        if isinstance(cfg.get(key), int):
            return cfg[key]
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        return find_routed_experts(text_cfg)
    return None


def read_index(model_path: str) -> dict | None:
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        return None
    try:
        return load_json(index_path)
    except (OSError, ValueError) as exc:
        print(f"[preflight] WARN  读取 {index_path} 失败：{exc}")
        return None


def check_expert_layout(index: dict | None) -> tuple[str, str]:
    if index is None:
        return "skip", "没有 model.safetensors.index.json，跳过权重布局检查"
    weight_map = index.get("weight_map", {})
    per_expert = re.compile(r"\.experts\.\d+\.")
    stacked = [name for name in weight_map if ".experts." in name and not per_expert.search(name)]
    if stacked:
        return (
            "error",
            f"发现 {len(stacked)} 个按层堆叠的专家权重（例如 {stacked[0]}），"
            "scale_down 只支持 per-expert 布局（.experts.<id>.<tensor>）",
        )
    return "ok", "checkpoint 为 per-expert 布局"


def weight_total_bytes(index: dict | None) -> int | None:
    if not index:
        return None
    total = (index.get("metadata") or {}).get("total_size")
    return int(total) if isinstance(total, (int, float)) else None


def read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("文件头不完整")
        (size,) = struct.unpack("<Q", raw)
        if size <= 0 or size > (256 << 20):
            raise ValueError(f"header 长度异常：{size}")
        return json.loads(f.read(size).decode("utf-8"))


def split_weight_bytes(model_path: str, index: dict) -> tuple[int, int] | None:
    """返回 (稠密字节数, 专家字节数)；任意一个 shard 读不了就返回 None。"""
    weight_map = index.get("weight_map") or {}
    files = sorted(set(weight_map.values()))
    if not files:
        return None
    dense = expert = 0
    for name in files:
        try:
            header = read_safetensors_header(os.path.join(model_path, name))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            print(f"[preflight] WARN  读取 {name} 的 safetensors header 失败：{exc}")
            return None
        for tensor, meta in header.items():
            if tensor == "__metadata__" or not isinstance(meta, dict):
                continue
            item = DTYPE_BYTES.get(str(meta.get("dtype", "")).upper())
            if item is None:
                print(f"[preflight] WARN  未知 dtype {meta.get('dtype')}（{tensor}），放弃精确估算")
                return None
            numel = 1
            for dim in meta.get("shape") or []:
                numel *= int(dim)
            size = numel * item
            if ".experts." in tensor:
                expert += size
            else:
                dense += size
    return dense, expert


def memory_line(
    label: str,
    dense: int,
    expert: int,
    dp: int,
    tp: int,
    pp: int,
    pcp: int,
    npu_mem_gb: float,
) -> tuple[float, str]:
    ep = max(dp * tp * pcp, 1)
    dense_per = dense / max(tp * pp, 1)
    expert_per = expert / ep
    per_npu = dense_per + expert_per
    ratio = per_npu / (npu_mem_gb * GIB)
    line = (
        f"{label} 每卡权重约 {per_npu / GIB:.1f} GiB / {npu_mem_gb:.0f} GiB（占比 {ratio * 100:.0f}%）："
        f"稠密 {dense_per / GIB:.1f} GiB（TP{tp} x PP{pp} 切分）+ "
        f"专家 {expert_per / GIB:.1f} GiB（EP{dp}x{tp}x{pcp}={ep} 切分），"
        f"KV 按 PP{pp} x PCP{pcp} 切 {pp * pcp} 份"
    )
    return ratio, line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dp-size", type=int, required=True)
    ap.add_argument("--tp-size", type=int, required=True)
    ap.add_argument("--pcp-size", type=int, default=1)
    ap.add_argument("--num-redundant-experts", type=int, required=True)
    ap.add_argument("--max-num-batched-tokens", type=int, required=True)
    ap.add_argument("--p-dp-size", type=int, default=1)
    ap.add_argument("--p-tp-size", type=int, default=2)
    ap.add_argument("--p-pcp-size", type=int, default=8)
    ap.add_argument("--p-pp-size", type=int, default=1)
    ap.add_argument("--npu-mem-gb", type=float, default=128.0)
    args = ap.parse_args()

    errors: list[str] = []
    warns: list[str] = []
    notes: list[str] = []

    cfg_path = os.path.join(args.model_path, "config.json")
    if not os.path.exists(cfg_path):
        print(f"[preflight] ERROR 找不到 {cfg_path}")
        return 1
    cfg = load_json(cfg_path)

    routed = find_routed_experts(cfg)
    if routed is None:
        errors.append("config.json 里找不到路由专家数字段（n_routed_experts / num_experts ...）")
        routed = 0

    ep_size = args.dp_size * args.tp_size * args.pcp_size
    physical = routed + args.num_redundant_experts
    notes.append(f"routed_experts={routed}, num_redundant_experts={args.num_redundant_experts}, ep_size={ep_size}")

    if ep_size > 1 and physical % ep_size != 0:
        errors.append(
            f"(routed {routed} + redundant {args.num_redundant_experts}) = {physical} "
            f"不能被 EP size {ep_size} 整除；显式指定 num_redundant_experts 时 vLLM 不会自动补齐"
        )
        num_local = 0
    else:
        num_local = physical // ep_size if ep_size else 0
        notes.append(f"num_physical_experts={physical}, 每个 EP rank 槽位={num_local}")

    if num_local:
        per_dp_slots = args.tp_size * args.pcp_size * num_local
        max_removals = args.num_redundant_experts // per_dp_slots
        notes.append(
            f"移除 1 个 DP rank 释放 {per_dp_slots} 个槽位；"
            f"num_redundant_experts={args.num_redundant_experts} 最多可连续移除 {max_removals} 个 DP rank"
        )
        if max_removals < 1:
            errors.append(
                f"冗余专家不足：移除 1 个 DP rank 需要 {per_dp_slots} 个槽位，"
                f"当前只有 {args.num_redundant_experts}"
            )

    index = read_index(args.model_path)
    status, msg = check_expert_layout(index)
    (errors if status == "error" else notes if status == "ok" else warns).append(msg)

    dense = expert = None
    crude = False
    if index is not None:
        split = split_weight_bytes(args.model_path, index)
        if split is not None:
            dense, expert = split
        else:
            total_bytes = weight_total_bytes(index)
            if total_bytes is not None:
                dense, expert = total_bytes, 0
                crude = True

    if dense is None:
        warns.append("读不到权重体积（model.safetensors.index.json 或 safetensors header），跳过每卡显存估算")
    else:
        notes.append(
            f"checkpoint 权重总计约 {(dense + expert) / GIB:.1f} GiB"
            f"（稠密 {dense / GIB:.1f} + 专家 {expert / GIB:.1f}）"
        )
        if crude:
            warns.append(
                "未能读取 safetensors header，退回粗估：全部权重按 TP x PP 平摊（偏保守，"
                "本轮只告警不报错）"
            )
        plans = (
            ("P", args.p_dp_size, args.p_tp_size, args.p_pp_size, args.p_pcp_size, P_TIGHT_TIP),
            ("D", args.dp_size, args.tp_size, 1, args.pcp_size, D_TIGHT_TIP),
        )
        for label, dp, tp, pp, pcp, tip in plans:
            ratio, line = memory_line(label, dense, expert, dp, tp, pp, pcp, args.npu_mem_gb)
            notes.append(line)
            if ratio > WEIGHT_RATIO_ERROR:
                text = f"{label} 权重就占掉 {ratio * 100:.0f}% 显存，基本拉不起来；{tip}"
                (warns if crude else errors).append(text)
            elif ratio > WEIGHT_RATIO_WARN:
                warns.append(f"{label} 权重占比 {ratio * 100:.0f}%，KV 与激活空间紧张；{tip}")

    quant_cfg = cfg.get("quantization_config") or {}
    quant_method = quant_cfg.get("quant_method")
    if quant_method and str(quant_method).lower() not in SUPPORTED_QUANT:
        warns.append(
            f"quantization_config.quant_method={quant_method}：scale_down 的权重 reload 只实现 "
            "unquantized / W8A8 / W4A8(msModelSlim)，其他格式会在恢复时被拒绝"
        )
    else:
        notes.append(f"quant_method={quant_method or '未量化'}")

    mc2_capacity = MC2_TOKENS_PER_RANK_LIMIT * args.tp_size
    if args.max_num_batched_tokens > mc2_capacity:
        errors.append(
            f"max_num_batched_tokens={args.max_num_batched_tokens} 超过 MC2 容量 {mc2_capacity}"
            f"（单 rank 上限 {MC2_TOKENS_PER_RANK_LIMIT} x TP {args.tp_size}），"
            "scale_down 要求每个可达 batch 都走 MC2"
        )
    else:
        notes.append(f"max_num_batched_tokens={args.max_num_batched_tokens} <= MC2 容量 {mc2_capacity}")
    warns.append(
        "启动后请确认 D 日志里没有 '[FT] scale_down will be rejected at recovery time'；"
        "该告警由 worker 加载完模型后按真实 cudagraph capture size 复核，有则缩容会在恢复时被拒"
    )

    for line in notes:
        print(f"[preflight] INFO  {line}")
    for line in warns:
        print(f"[preflight] WARN  {line}")
    for line in errors:
        print(f"[preflight] ERROR {line}")
    print(f"[preflight] {'FAILED' if errors else 'OK'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
