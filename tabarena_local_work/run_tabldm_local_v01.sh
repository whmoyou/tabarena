#!/usr/bin/env bash
# =============================================================================
# TabArena-v0.1 评测执行脚本 (tabldm_local)
#
# 说明:
#   1. 本脚本只负责组装参数并调用 run_tabldm_local_v01.py。
#   2. 下面【参数说明区】逐项说明每个参数的作用、默认值和用途。
#   3. 所有参数既可以通过同名环境变量覆盖, 也可以在命令行直接传参数
#      (命令行参数会追加在最后, 优先级最高, 等价于直接传给 python 脚本)。
#   4. 榜单评估固定使用 TabArena-v0.1 官方完整基线 (TabArenaContext 加载全部方法),
#      不提供"只挑选部分 baseline"的参数。
#
# 用法:
#   bash tabarena_local_work/run_tabldm_local_v01.sh
#   bash tabarena_local_work/run_tabldm_local_v01.sh plan --num-gpus 1
#   bash tabarena_local_work/run_tabldm_local_v01.sh all --subset lite --datasets diabetes
#   bash tabarena_local_work/run_tabldm_local_v01.sh all \
#       --subset full --protocol official --save-name my_run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# -----------------------------------------------------------------------------
# ============================== 参数说明区 ===================================
# -----------------------------------------------------------------------------
#
# 【阶段】
#   STAGE                 (位置参数, 默认 all)
#     要执行的阶段: all / plan / run / evaluate。
#     all = run -> evaluate; run = 拟合 (已有缓存会跳过); evaluate = 只读缓存并打分。
#     是否必要: 必要, 用于分步重跑或只跑某一阶段。
#
# 【运行环境】
#   PYTHON_BIN            (默认 /mnt/ai-car-miks/wanghong17/tabarena_update/.venv/bin/python)
#     执行评测的 Python 解释器 (tabarena[benchmark] 环境)。
#     是否必要: 必要, 不同机器路径不同时需改。
#
# 【本地数据 / 榜单缓存】
#   OPENML_CACHE          (默认 /mnt/ai-car-miks/wanghong17/shared-tools/.openml-cache)
#     数据集和切分缓存 (OpenML root); 等价于环境变量 TA_OPENML_CACHE。
#     是否必要: 必要, 指向已准备好的本地缓存。
#   TABARENA_CACHE        (默认 /mnt/ai-car-miks/wanghong17/shared-tools/tabarena-cache)
#     TabArena 榜单基线结果缓存 (baselines/leaderboard 数据); 等价于 TABARENA_CACHE。
#     是否必要: 必要, 指向已准备好的本地榜单缓存。
#   SUBSET                (默认 lite)
#     运行子集: full = 全部 816 个任务; lite = 每个数据集第 1 个切分 (51 个任务);
#     也可以是 TabArenaContext 子集名 (classification / binary / multiclass / regression 等)。
#     是否必要: 必要, 正式完整评测用 full, 快速验证用 lite。
#   DATASETS              (默认空 = 子集内全部数据集)
#     逗号分隔的数据集名, 限制本次只跑某些数据集。
#     是否必要: 可选, 用于局部排查/重跑单个数据集。
#   PROTOCOL              (默认 single)
#     拟合协议: single = 整训练集单次拟合 (无验证, 快);
#     official = 8 折 bag + 全量 refit (官方协议, 约 9 倍耗时)。
#     是否必要: 必要, 正式对比榜单应使用 official。
#
# 【模型代码与 Checkpoint】
#   TABLDM_SRC            (默认 /mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm)
#     包含 tabldm 包的源码根目录。
#     是否必要: 必要, 本模型是本地源码不是 pip 包。
#   CLS_CKPT              (默认 .../results/ckpt/cls-18000.eval.ckpt)
#     分类 (binary/multiclass) checkpoint。
#     是否必要: 必要。
#   REG_CKPT              (默认 .../results/ckpt/reg-18000.eval.ckpt)
#     回归 checkpoint。
#     是否必要: 必要。
#
# 【参数透传】
#   PASSTHROUGH_PARAMS_JSON (默认空 = estimator 默认参数)
#     传给 TabLDMv2Classifier / TabLDMv2Regressor 的 JSON 对象字符串,
#     例如 '{"enhance": false, "n_estimators": 8}'。
#     是否必要: 可选, 需要覆盖 estimator 默认参数时使用。
#   RANDOM_STATE          (默认 0)
#     estimator random_state; PASSTHROUGH_PARAMS_JSON 里显式给的 random_state 优先。
#     是否必要: 可选, 正式评测保持默认 0。
#   CONFIGS               (默认 0)
#     额外随机配置数; 0 = 只跑默认配置 (当前模型无搜索空间, 只支持 0)。
#     是否必要: 固定为 0 即可。
#
# 【榜单输出】
#   SCORE_SUBSETS         (默认 full,classification,binary,multiclass,regression)
#     需要输出榜单的子集标签, 逗号分隔; full = 本次运行覆盖的全部任务。
#     是否必要: 可选, 只关心总榜时可设为 full。
#
# 【保存路径 / 保存名】
#   SAVE_ROOT             (默认 ./outputs_v01)
#     输出根目录; 结果写在 <SAVE_ROOT>/<SAVE_NAME>/。
#     是否必要: 可选, 需要指定存储位置时修改。
#   SAVE_NAME             (默认空 = tabldm_local_v01_<SUBSET>[_official])
#     本次运行的保存名, 同时决定输出目录名和实验缓存名。
#     是否必要: 可选, 区分不同实验时设置。
#   SHARD                 (默认空)
#     多卡并行时把数据集按 I/N 分片 (仅 run 阶段生效), 例如 0/4。
#     完成后用 evaluate 阶段统一读取共享缓存并打分。
#     是否必要: 可选, 多卡并行时使用。
#
# 【本地运行资源】
#   NUM_GPUS              (默认空 = 自动检测)
#     拟合使用的 GPU 数; 0 = 强制 CPU; 1 = 单卡。
#     是否必要: 必要 (取决于机器是否有 GPU)。
#   NUM_CPUS              (默认空 = 自动检测)
#     拟合可用的 CPU 核数。
#     是否必要: 可选, 按机器资源调整。
#   TIME_LIMIT_S          (默认空 = 官方默认 3600 秒)
#     单个任务的拟合时间上限 (秒)。
#     是否必要: 可选, 一般保持默认。
#
# 【csv 中所有参数都可通过同名环境变量设置; 命令行参数会覆盖它们】
# -----------------------------------------------------------------------------

# ------------------------------ 默认值 ------------------------------
PYTHON_BIN="${PYTHON_BIN:-/mnt/ai-car-miks/wanghong17/tabarena_update/.venv/bin/python}"

OPENML_CACHE="${OPENML_CACHE:-/mnt/ai-car-miks/wanghong17/shared-tools/.openml-cache}"
TABARENA_CACHE="${TABARENA_CACHE:-/mnt/ai-car-miks/wanghong17/shared-tools/tabarena-cache}"
SUBSET="${SUBSET:-full}"
DATASETS="${DATASETS:-}"
PROTOCOL="${PROTOCOL:-single}"

TABLDM_SRC="${TABLDM_SRC:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm}"
CLS_CKPT="${CLS_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/cls-18000.eval.ckpt}"
REG_CKPT="${REG_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/reg-18000.eval.ckpt}"

PASSTHROUGH_PARAMS_JSON="${PASSTHROUGH_PARAMS_JSON:-}"
RANDOM_STATE="${RANDOM_STATE:-0}"
CONFIGS="${CONFIGS:-0}"

SCORE_SUBSETS="${SCORE_SUBSETS:-full,classification,binary,multiclass,regression}"

SAVE_ROOT="${SAVE_ROOT:-/mnt/ai-car-miks/wanghong17/model_eval_result/tabarena/test_first_1222/outputs_v01}"
SAVE_NAME="${SAVE_NAME:-}"
SHARD="${SHARD:-}"

NUM_GPUS="${NUM_GPUS:-}"
NUM_CPUS="${NUM_CPUS:-}"
TIME_LIMIT_S="${TIME_LIMIT_S:-}"

STAGE="${STAGE:-all}"

# ------------------------------ 参数组装 ------------------------------
if [[ $# -gt 0 && ( "$1" == "all" || "$1" == "plan" || "$1" == "run" || "$1" == "evaluate" ) ]]; then
    STAGE="$1"
    shift
fi

ARGS=("$STAGE")
[[ -n "$OPENML_CACHE" ]] && ARGS+=(--openml-cache "$OPENML_CACHE")
[[ -n "$TABARENA_CACHE" ]] && ARGS+=(--tabarena-cache "$TABARENA_CACHE")
[[ -n "$SUBSET" ]] && ARGS+=(--subset "$SUBSET")
[[ -n "$DATASETS" ]] && ARGS+=(--datasets "$DATASETS")
[[ -n "$PROTOCOL" ]] && ARGS+=(--protocol "$PROTOCOL")
[[ -n "$TABLDM_SRC" ]] && ARGS+=(--tabldm-src "$TABLDM_SRC")
[[ -n "$CLS_CKPT" ]] && ARGS+=(--cls-ckpt "$CLS_CKPT")
[[ -n "$REG_CKPT" ]] && ARGS+=(--reg-ckpt "$REG_CKPT")
[[ -n "$PASSTHROUGH_PARAMS_JSON" ]] && ARGS+=(--params-json "$PASSTHROUGH_PARAMS_JSON")
[[ -n "$RANDOM_STATE" ]] && ARGS+=(--random-state "$RANDOM_STATE")
[[ -n "$CONFIGS" ]] && ARGS+=(--configs "$CONFIGS")
[[ -n "$SCORE_SUBSETS" ]] && ARGS+=(--score-subsets "$SCORE_SUBSETS")
[[ -n "$SAVE_ROOT" ]] && ARGS+=(--save-root "$SAVE_ROOT")
[[ -n "$SAVE_NAME" ]] && ARGS+=(--save-name "$SAVE_NAME")
[[ -n "$SHARD" ]] && ARGS+=(--shard "$SHARD")
[[ -n "$NUM_GPUS" ]] && ARGS+=(--num-gpus "$NUM_GPUS")
[[ -n "$NUM_CPUS" ]] && ARGS+=(--num-cpus "$NUM_CPUS")
[[ -n "$TIME_LIMIT_S" ]] && ARGS+=(--time-limit-s "$TIME_LIMIT_S")

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/packages/tabarena/src:${REPO_ROOT}/packages/bencheval/src:${REPO_ROOT}/packages/tabflow/src:${TABLDM_SRC}${PYTHONPATH:+:${PYTHONPATH}}"

exec "$PYTHON_BIN" -P "$SCRIPT_DIR/run_tabldm_local_v01.py" "${ARGS[@]}" "$@"
