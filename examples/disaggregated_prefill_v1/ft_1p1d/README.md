# 1P1D + FT（retry / scale_down）拉起脚本 — DeepSeek-V4-Pro / Flash

适用版本：vllm-ascend 0.34（分支 `ascend_main_1214`）+ vLLM 0.34。
拓扑：**P 单机**（16 卡）＋ **D 双机**（32 卡），并行度由档位决定：
`dsv4_pro` = P `DP1 x TP2 x PCP8` / D `DP16 x TP2`（每机 8 rank x 2 卡）；
`dsv4_flash` = P `DP2 x TP1 x PCP8` / D `DP32 x TP1`（每机 16 rank x 1 卡）。
FT 只在 D 侧开启；P 侧不启用 FT，因此 P 可以用 PCP8。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `ft_config.sh` | 统一配置：模型路径、三个节点 IP、端口、拓扑、FT/EPLB 参数、环境变量、参数拼装、校验 |
| `ft_preflight.py` | 拉起前静态校验（只用标准库）：冗余专家整除、缩容容量、权重布局、量化格式、MC2 容量、每卡权重估算 |
| `run_prefill.sh` | P 的单个 DP rank（DP=1 时就是整个 P 实例；DP>1 时每个 rank 一个进程 + 一个端口） |
| `run_decode_rank.sh` | D 的单个 DP rank（external LB：一个进程 = 一个 api-server + 一个 engine） |
| `start_1p1d.sh` | 入口：`--role prefill\|decode\|proxy\|all`、`--dry-run`、`--skip-preflight` |
| `ft_ctl.sh` | 编排器侧命令：`status` / `retry` / `scale_down` / `wait-healthy` |

## 2. 用法

三台机器用同一份脚本，各自设置自己的 IP 与网卡：

```bash
# 三个节点都设置（IP 换成实际值）
export P_NODE_IP=10.0.0.10
export D_NODE0_IP=10.0.0.11
export D_NODE1_IP=10.0.0.12
export MODEL_PATH=/path/to/DeepSeek-V4-Pro-0813-w4a8

# P 节点
NIC_NAME=eth0 LOCAL_IP=10.0.0.10 ./start_1p1d.sh --role prefill

# D 节点 0 / 节点 1（各拉起本机 8 个 rank，端口 8000..8007 / 8008..8015）
NIC_NAME=eth0 LOCAL_IP=10.0.0.11 ./start_1p1d.sh --role decode
NIC_NAME=eth0 LOCAL_IP=10.0.0.12 ./start_1p1d.sh --role decode

# 任一能访问三台的节点起 proxy（入口 0.0.0.0:1999）
NIC_NAME=eth0 LOCAL_IP=10.0.0.10 ./start_1p1d.sh --role proxy
```

先看计划不启动：`./start_1p1d.sh --role decode --dry-run`。
所有标量参数都能用同名环境变量覆盖，完整清单见 `ft_config.sh`。

### 2.1 P 侧默认值：优先保证 A3 单机拉起

`dsv4_pro` 的 P 单机 16 卡默认 `DP1 x TP2 x PCP8`，并把上下文与并发取保守值（`P_MAX_MODEL_LEN=65536`、`P_MAX_NUM_SEQS=8`）；
`dsv4_flash` 的 P 按官网取 `DP2 x TP1 x PCP8`（两个 rank，各 8 卡，端口 `P_HTTP_PORT` 与 `+1`）。
`ft_preflight.py` 会读每个 safetensors shard 的 header，把权重拆成稠密与专家两部分估算每卡占用
（稠密按 `TP x PP` 切分，专家按 EP = `DP x TP x PCP` 切分；读不到 header 时退回 `metadata.total_size` 粗估，只告警不报错）：

| 权重占单卡显存 | 处理 |
|---|---|
| <= 55% | 直接用默认值 |
| 55% ~ 80% | 空间紧张：`P_PP_SIZE=2 P_PCP_SIZE=4`（权重再切一半，KV 仍切 8 份），或加 `P_DP_SIZE` |
| > 80% | 基本拉不起来：`P_TP_SIZE=16 P_PCP_SIZE=1`（权重切 16 份，但 MLA 的 KV latent 不按 TP 切分，需同时调小 `P_MAX_MODEL_LEN` / `P_MAX_NUM_SEQS`） |

PP>1 时若自动分层不合适，用 `P_PP_LAYER_PARTITION` 指定（官网 A3 示例用 `"32,29"`）。
拉起来之后可以逐步把 `P_MAX_MODEL_LEN` / `P_MAX_NUM_SEQS` 调回去。
D 侧同样会估算：占比过高时只能改 D 拓扑（会改变 EP size 与冗余专家整除关系，改完必须重跑 preflight）。

### 2.2 模型档位（`--profile` / `MODEL_PROFILE`）

| 项 | `dsv4_pro`（默认） | `dsv4_flash` |
|---|---|---|
| 权重 | `DeepSeek-V4-Pro-0813-w4a8` | `DeepSeek-V4-Flash-0731-w8a8` |
| P 并行 | DP1 x TP2 x PCP8（1 个 rank，16 卡） | DP2 x TP1 x PCP8（2 个 rank，各 8 卡） |
| D 并行 | DP16 x TP2（每机 8 rank x 2 卡） | DP32 x TP1（每机 16 rank x 1 卡） |
| EP size | 32 | 32 |
| max-model-len | P 65536 / D 150000 | P 512000 / D 512000 |
| P batched tokens / seqs | 4096 / 8 | 16384 / 16 |
| D batched tokens / seqs | 180 / 30 | 480 / 60 |
| KV 连接器 | MooncakeConnectorV2 | MooncakeHybridConnector |
| HCCL_BUFFSIZE | P 1024 / D 1800 | P 1800 / D 2400 |

两个档位都按官网 A3 1P1D 示例取值，D 侧 EP size 都是 32，冗余专家 64 的整除关系一致。
Flash 的 P 按官网原样用 `DP2 x TP1 x PCP8`：每个 rank 一个进程 + 一个 api-server（端口 `P_HTTP_PORT`、`+1`），
proxy 会登记全部 prefiller 端点；P 侧 DP>1 时显式传 `--data-parallel-rank`（vLLM 0.34 会隐式打开 external LB）。
Flash 的官网 D 是单机 DP16 x TP1，这里按你的双机拓扑改成 DP32 x TP1：卡数翻倍但 EP 不变。
scale_down 的权重 reload 对 w4a8（Pro）与 w8a8（Flash）都支持。

```bash
# 三个节点统一加 --profile
NIC_NAME=eth0 LOCAL_IP=10.0.0.10 ./start_1p1d.sh --role prefill --profile dsv4_flash
NIC_NAME=eth0 LOCAL_IP=10.0.0.11 ./start_1p1d.sh --role decode  --profile dsv4_flash
NIC_NAME=eth0 LOCAL_IP=10.0.0.12 ./start_1p1d.sh --role decode  --profile dsv4_flash
NIC_NAME=eth0 LOCAL_IP=10.0.0.10 ./start_1p1d.sh --role proxy   --profile dsv4_flash

# ft_ctl 也要带同一档位，否则端口与 rank 分布会按默认档位算
./ft_ctl.sh status --profile dsv4_flash
```

档位只决定默认值：`MODEL_PATH`、`D_DP_SIZE`、`D_TP_SIZE`、`KV_CONNECTOR` 等任何一项都能用同名环境变量覆盖。

## 3. 代码核对过的硬约束（脚本已按此生成）

| 约束 | 依据 | 脚本里的落点 |
|---|---|---|
| FT 要求单 api-server 进程 | vLLM 0.34 `vllm/config/parallel.py`（`enable_fault_tolerance` + `_api_process_count > 1` 直接报错） | `--api-server-count 1` |
| FT 只支持 external LB | 同上；显式传 `--data-parallel-rank` 会隐式打开 external LB | `--data-parallel-rank` + `--data-parallel-size-local 1` + `--data-parallel-external-lb` |
| scale_down 必须有 EPLB 且 `num_redundant_experts > 0` | `npu_worker_sentinel.py:185-200` | `--enable-eplb --eplb-config.num_redundant_experts 64` |
| 每个可达 batch 都必须走 MC2 / MegaMoe | `npu_worker_sentinel.py:237-266`（`max(max_num_batched_tokens, max(cudagraph_capture_sizes))` 超出 MC2 容量即拒绝） | D 用 `--max-num-batched-tokens 180`；preflight 静态检查；启动后自动 grep 告警 |
| MC2 单 rank 上限 512 token | `ascend_forward_context.py:41`，容量 = `min(ceil(max_tokens/tp), 512) * tp` | preflight 校验 `max_num_batched_tokens <= 512 * TP` |
| MC2 路径要求 `enable_fused_mc2=0`、不支持 hierarchy、需要 `npu_moe_distribute_dispatch_v2`（aclnn V3+） | `npu_worker_sentinel.py:205-225` | D 的 additional-config 不设 `enable_fused_mc2`（默认 0）；P 侧才开 1 |
| A5（950）不支持 scale_down | `npu_worker_sentinel.py:186-189`、`ascend_config.py:1276` | 注释说明；目标硬件为 A3 超节点 |
| 权重 reload 只实现 unquantized / W8A8 / W4A8(msModelSlim "ascend") | `worker/sentinel/eplb_quant_schemes.py` | preflight 检查 `quantization_config.quant_method` |
| 只支持 per-expert checkpoint（`.experts.<id>.`） | `worker/sentinel/eplb_redistribute.py:274+` | preflight 扫 `model.safetensors.index.json` |
| drafter（投机解码）必须注册 EPLB 且 EP size 与主模型一致，否则 scale_down 报错 | `npu_worker_sentinel.py:342+` | D 侧默认关闭投机解码（`D_ENABLE_SPEC=0`） |
| 缩容容量：幸存物理槽位必须仍覆盖全部逻辑专家 | `redistribute_expert_placement` 槽位不足即 `RuntimeError` | preflight 计算可移除的 DP rank 数 |

缩容容量公式（preflight 用的就是这个）：

```
num_local_experts = (num_routed_experts + num_redundant_experts) / ep_size        # ep_size = DP x TP x PCP
可移除的 DP rank 数 = floor(num_redundant_experts / (TP x PCP x num_local_experts))
```

以 `routed=256、redundant=64、DP16 x TP2` 为例：EP=32，每 rank 10 槽，移除 1 个 DP rank 释放 20 槽，
**64 个冗余专家最多连续移除 3 个 DP rank**。真实专家数由 preflight 从 `config.json` 读取，不依赖这个假设。

## 4. 与 `ft特性限制.xlsx` 的差异（已按代码更新）

| xlsx 写法 | 本分支代码 | 处理 |
|---|---|---|
| `--ft-communication-abort-timeout` | 已不存在；改为 `additional-config.npu_op_timeout_seconds`（`ascend_config.py:879`，默认 60，FT 下必须 >= 1） | 脚本用 `npu_op_timeout_seconds`；它同时派生 `HCCL_EXEC_TIMEOUT=N`、`HCCL_EVENT_TIMEOUT=N+1` 和 `set_op_timeout_ms` |
| scale_down 只支持 w8a8 | 已支持 unquantized / W8A8 / **W4A8（仅 msModelSlim "ascend"）** | preflight 按新规则检查；DSV4-Pro 的 w4a8(ascend) 可用，w4a4c8 / 原生 MXFP4 不在支持列表 |
| scale_down 不支持 MTP | 代码支持 drafter，但要求 drafter 注册 EPLB 且 EP size 一致 | 默认仍关闭 D 侧投机解码，`D_ENABLE_SPEC=1` 可开 |
| 需要手动设 `TASK_QUEUE_ENABLE=0`、`HCCL_ASYNC_ERROR_HANDLING=0` | FT 开启时由 `platform.py:629-659` 自动设置（TP>1 才设后者） | 脚本仍显式导出以避免覆盖告警 |
| `enable_dsa_cp: false` | 本分支没有这个键 | 忽略 |
| `recompute_scheduler_enable` 写在顶层 | 必须在 `additional_config.scheduler_config` 下（`ascend_config.py:2043/2082`） | 脚本按 `scheduler_config` 嵌套 |
| Sheet1：all2all 后端必须 deepep_low_latency / nixl_ep | Ascend 不适用：MC2 没有 kernel mask，`npu_communicator.py:39` `support_fault_tolerance = False`，故障靠算子超时暴露 | 不设 all2all 后端 |

## 5. 运行期：retry / scale_down

```bash
./ft_ctl.sh status                 # 查每个 D rank 的 /v1/fault_tolerance/status
./ft_ctl.sh retry                  # 全员 retry（同一 request_id 发给所有幸存 engine）
./ft_ctl.sh scale_down --ranks 3   # 移除 DP rank 3（用启动时的原始编号）
./ft_ctl.sh scale_down --ranks 0 --dp-master-ip 10.0.0.12 --dp-store-port 12345
./ft_ctl.sh wait-healthy --timeout 600
```

要点（vLLM 0.34 `vllm/entrypoints/serve/fault_tolerance/api_router.py`、`vllm/v1/fault_tolerance/utils.py`）：

- `POST /v1/fault_tolerance/apply` 立即返回 202，必须轮询 `GET /v1/fault_tolerance/status`；
- 一轮恢复必须用同一个 `request_id` 发给每个幸存 engine，重复发送同一 request_id 不会被去重；
- `removed_dp_ranks` 用启动时的原始 rank 编号；移除当前最低存活 rank（DP store master）时必须带 `dp_master_ip` 和 `dp_store_port`；
- scale_down 一旦通过前置校验，中途失败不可回退（engine 变 dead，需要整体重建）；
- 超节点硬件超时代答默认 23s，恢复指令会等代答结束后才继续。

## 6. 启动后必须确认

1. D 日志里没有 `[FT] scale_down will be rejected at recovery time`。这条由 worker 加载完模型后按真实
   cudagraph capture size 复核（`npu_worker_sentinel.py:150-157`），有则缩容会在恢复时被拒；
   处理办法：降低 `D_MAX_NUM_BATCHED_TOKENS`，或 `D_ENABLE_PREFILL_MC2=1` 让 MC2 容量按调度预算推导。
2. `./ft_ctl.sh status` 里所有 rank 为 `healthy`。

## 7. 未验证 / 需要真机确认

- 脚本没有在 NPU 机器上跑过；本机没有 bash / WSL，shell 语法只做了人工复核（Python 侧 preflight 已自测）。
- `dsv4_flash` 的 P 侧 `DP2 x TP1 x PCP8`（每 rank 独立进程与端口、proxy 登记两个端点）按官网配置生成，未在真机验证。
- `D_MAX_NUM_BATCHED_TOKENS=180` 与默认 cudagraph capture size 的组合是否让所有可达 batch 走 MC2，需以第 6 节第 1 条的日志为准。
- D 侧 DSpark 投机解码与 scale_down 的组合（`D_ENABLE_SPEC=1`）未验证，失败不可回退，建议先在无 FT 环境验证。
- P 侧默认值按“A3 单机一定能拉起来”取保守值，权重是否能放下以 preflight 的估算为准（估算基于 checkpoint 的 `metadata.total_size`，未计入 NZ 格式的额外填充与运行时激活）；真机拉起后再逐步调大上下文与并发。
- P 单机加 PP（`P_PP_SIZE=2`）的组合没有在真机验证过；官网只在跨 2 节点的 P 上用过 PP2。
