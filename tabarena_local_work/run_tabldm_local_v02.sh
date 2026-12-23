#!/usr/bin/env bash
# =============================================================================
# TabArena-v0.2 评测执行脚本 (tabldm_local)
#
# 说明:
#   1. 本脚本只负责组装参数并调用 run_tabldm_local_v02.py。
#   2. 下面【参数说明区】逐项说明每个参数的作用、默认值和用途。
#   3. 所有参数既可以通过同名环境变量覆盖, 也可以在命令行直接传参数
#      (命令行参数会追加在最后, 优先级最高, 等价于直接传给 python 脚本)。
#   4. 榜单评估固定使用 TabArena-v0.2 官方 ledger 的完整 roster (22 个方法),
#      不再提供"只挑选部分 baseline"的参数; 官方结果从 OFFICIAL_RESULTS_HUB 拉取。
#
# 用法:
#   bash tabarena_local_work/run_tabldm_local_v02.sh
#   bash tabarena_local_work/run_tabldm_local_v02.sh plan --gpus 1
#   GPUS=2 SAVE_NAME=my_run bash tabarena_local_work/run_tabldm_local_v02.sh all
#   bash tabarena_local_work/run_tabldm_local_v02.sh all \
#       --subset core --gpus 1 --params-json '{"enhance": false}'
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
#     要执行的阶段: all / certify / plan / prepare / run / evaluate。
#     all = 依次执行 certify(可选) -> plan -> prepare -> run -> evaluate。
#     是否必要: 必要, 用于分步重跑或只跑某一阶段。
#
# 【运行环境】
#   PYTHON_BIN            (默认 /mnt/ai-car-miks/wanghong17/tabarena_update/.venv/bin/python)
#     执行评测的 Python 解释器 (tabarena[benchmark] 环境)。
#     是否必要: 必要, 不同机器路径不同时需改。
#
# 【数据 / Release】
#   RELEASE               (默认 TabArena-v0.2-dev-hub@2026.12.0-rc8)
#     Data Foundry release 名称, 决定数据集、切分和指标。
#     是否必要: 必要, 正式评测应使用当前官方 release。
#   RELEASE_STORE         (默认空 = Data Foundry 默认 store)
#     本地 release 文件夹; 设置后作为 DATA_FOUNDRY_RELEASE_STORE。
#     是否必要: 可选, 离线或自定义 release 时需要。
#   SUBSET                (默认 core)
#     TabArena-v0.2 运行子集: core = 正式 leaderboard 子集; full = 全部切分;
#     lite = 每个数据集第一个切分 (仅用于 pilot/快速验证, 不是正式榜单)。
#     是否必要: 必要, 正式评测用 core, 快速测试才用 lite。
#   DATASETS              (默认空 = subset 内全部数据集)
#     逗号分隔的数据集名, 限制本次只跑某些数据集。
#     是否必要: 可选, 用于局部排查/重跑单个数据集。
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
#
# 【评测 / 证书】
#   METHOD_NAME 固定为 tabldm_local, 不需要单独配置。
#   CERTIFICATE_DIR       (默认 ./certificates)
#     certify 证书输出与 plan 读取目录。
#     是否必要: 可选, 正式做 certify 时必须保持一致。
#   CERTIFY_TIER          (默认 fast)
#     certify 等级: fast / contamination。
#     是否必要: 可选, 正式提交应通过 fast。
#   CERTIFY_FIT_BUDGET_S  (默认空 = certify 内部默认预算)
#     certify 检查时的拟合时间预算 (秒)。
#     是否必要: 可选, 一般不需要改。
#   UNCERTIFIED_REASON    (默认 "local tabldm_local evaluation run (certify not completed)")
#     没有证书时允许 plan 的理由; 设为空字符串表示必须持有证书才能 plan。
#     是否必要: 可选, 正式评测请设为空并先跑 certify。
#   REFERENCE_ENTRY       (默认空 = 官方配置 "XGBoost (default)")
#     榜单做缺失值填充和 Elo 锚定的参考条目。
#     是否必要: 可选, 正式榜单保持官方配置即可。
#   MAX_IMPUTED_SHARE     (默认空 = 官方配置 None)
#     允许进入 headline 的最大 imputed 比例。
#     是否必要: 可选, 一般保持官方配置。
#   MAX_FAILED_SHARE_OF_DATASET (默认空 = 官方配置 None)
#     单个数据集失败比例超过该值时整数据集 imputation。
#     是否必要: 可选, 一般保持官方配置。
#   OFFICIAL_RESULTS_HUB  (默认 LennartPurucker/TabArena-v0.2-results)
#     TabArena-v0.2 官方结果所在的 Hugging Face storage bucket;
#     评估前会拉取其完整方法名单的结果, 用于组成完整官方榜单。
#     是否必要: 必要 (除非 BUCKET_ROOT 已提前放好完整官方结果)。
#   PULL_OFFICIAL_RESULTS (默认 true)
#     是否在 evaluate 前自动拉取官方结果到 bucket。
#     是否必要: 可选, 离线已有 bucket 时设为 false。
#
# 【保存路径 / 保存名】
#   SAVE_ROOT             (默认 ./outputs_v02)
#     输出根目录; 结果写在 <SAVE_ROOT>/<SAVE_NAME>/。
#     是否必要: 可选, 需要指定存储位置时修改。
#   SAVE_NAME             (默认空 = tabldm_local_v02_<SUBSET>[_<STUDY>])
#     本次运行的保存名, 同时决定输出目录名。
#     是否必要: 可选, 区分不同实验时设置。
#   BUCKET_ROOT           (默认空 = <output_dir>/bucket)
#     已有 results bucket 文件夹; 设置后 tabldm_local 的结果和官方结果都放在这里,
#     也用于复用之前拉取过的官方结果、避免重复下载。
#     是否必要: 可选, 正式评测或复用官方结果时建议设置。
#
# 【本地运行资源】
#   WORKERS               (默认 1)
#     tabflow 本地启动的 worker 进程数。
#     是否必要: 可选, 多卡/大内存机器可增加并行。
#   GPUS                  (默认 1)
#     每个 worker 使用的 GPU 数量; 无 GPU 机器测试设为 0。
#     是否必要: 必要 (取决于机器是否有 GPU)。
#   CPUS_PER_WORKER       (默认 16)
#     每个 worker 分配的 CPU 核数。
#     是否必要: 可选, 按机器资源调整。
#   MEMORY_GB             (默认 64)
#     每个 worker 的主机内存上限 (GB), 传给 tabflow launch --memory-gb;
#     不是 GPU 显存。
#     是否必要: 必要, 应不超过节点/容器实际可用内存。
#   WORKER_HOURS          (默认 24)
#     worker 作业的时间上限 (小时)。
#     是否必要: 可选。
#   EVAL_WORKERS          (默认 1)
#     评估阶段并行计算 entry 的线程数。
#     是否必要: 可选, 大数据集可调大加速评估。
#
# 【csv 中所有参数都可通过同名环境变量设置; 命令行参数会覆盖它们】
# -----------------------------------------------------------------------------

# ------------------------------ 默认值 ------------------------------
PYTHON_BIN="${PYTHON_BIN:-/mnt/ai-car-miks/wanghong17/tabarena_update/.venv/bin/python}"

RELEASE="${RELEASE:-TabArena-v0.2-dev-hub@2026.12.0-rc8}"
RELEASE_STORE="${RELEASE_STORE:-}"
SUBSET="${SUBSET:-core}"
DATASETS="${DATASETS:-}"
STUDY="${STUDY:-}"
CONFIGS="${CONFIGS:-1}"

TABLDM_SRC="${TABLDM_SRC:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm}"
CLS_CKPT="${CLS_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/cls-18000.eval.ckpt}"
REG_CKPT="${REG_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/reg-18000.eval.ckpt}"

PASSTHROUGH_PARAMS_JSON="${PASSTHROUGH_PARAMS_JSON:-}"

CERTIFICATE_DIR="${CERTIFICATE_DIR:-${SCRIPT_DIR}/certificates}"
CERTIFY_TIER="${CERTIFY_TIER:-fast}"
CERTIFY_FIT_BUDGET_S="${CERTIFY_FIT_BUDGET_S:-}"
UNCERTIFIED_REASON="${UNCERTIFIED_REASON-local tabldm_local evaluation run (certify not completed)}"
REFERENCE_ENTRY="${REFERENCE_ENTRY:-}"
MAX_IMPUTED_SHARE="${MAX_IMPUTED_SHARE:-}"
MAX_FAILED_SHARE_OF_DATASET="${MAX_FAILED_SHARE_OF_DATASET:-}"

OFFICIAL_RESULTS_HUB="${OFFICIAL_RESULTS_HUB:-LennartPurucker/TabArena-v0.2-results}"
PULL_OFFICIAL_RESULTS="${PULL_OFFICIAL_RESULTS:-true}"

SAVE_ROOT="${SAVE_ROOT:-${SCRIPT_DIR}/outputs_v02}"
SAVE_NAME="${SAVE_NAME:-}"
BUCKET_ROOT="${BUCKET_ROOT:-}"

WORKERS="${WORKERS:-1}"
GPUS="${GPUS:-1}"
CPUS_PER_WORKER="${CPUS_PER_WORKER:-16}"
MEMORY_GB="${MEMORY_GB:-64}"
WORKER_HOURS="${WORKER_HOURS:-24}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"

STAGE="${STAGE:-all}"

# ------------------------------ 参数组装 ------------------------------
if [[ $# -gt 0 && ( "$1" == "all" || "$1" == "certify" || "$1" == "plan" || "$1" == "prepare" || "$1" == "run" || "$1" == "evaluate" ) ]]; then
    STAGE="$1"
    shift
fi

ARGS=("$STAGE")
[[ -n "$RELEASE" ]] && ARGS+=(--release "$RELEASE")
[[ -n "$RELEASE_STORE" ]] && ARGS+=(--release-store "$RELEASE_STORE")
[[ -n "$SUBSET" ]] && ARGS+=(--subset "$SUBSET")
[[ -n "$DATASETS" ]] && ARGS+=(--datasets "$DATASETS")
ARGS+=(--study "$STUDY")
[[ -n "$CONFIGS" ]] && ARGS+=(--configs "$CONFIGS")
[[ -n "$TABLDM_SRC" ]] && ARGS+=(--tabldm-src "$TABLDM_SRC")
[[ -n "$CLS_CKPT" ]] && ARGS+=(--cls-ckpt "$CLS_CKPT")
[[ -n "$REG_CKPT" ]] && ARGS+=(--reg-ckpt "$REG_CKPT")
[[ -n "$PASSTHROUGH_PARAMS_JSON" ]] && ARGS+=(--params-json "$PASSTHROUGH_PARAMS_JSON")
[[ -n "$CERTIFICATE_DIR" ]] && ARGS+=(--certificate-dir "$CERTIFICATE_DIR")
[[ -n "$CERTIFY_TIER" ]] && ARGS+=(--certify-tier "$CERTIFY_TIER")
[[ -n "$CERTIFY_FIT_BUDGET_S" ]] && ARGS+=(--certify-fit-budget-s "$CERTIFY_FIT_BUDGET_S")
ARGS+=(--uncertified-reason "$UNCERTIFIED_REASON")
[[ -n "$REFERENCE_ENTRY" ]] && ARGS+=(--reference-entry "$REFERENCE_ENTRY")
[[ -n "$MAX_IMPUTED_SHARE" ]] && ARGS+=(--max-imputed-share "$MAX_IMPUTED_SHARE")
[[ -n "$MAX_FAILED_SHARE_OF_DATASET" ]] && ARGS+=(--max-failed-share-of-dataset "$MAX_FAILED_SHARE_OF_DATASET")
[[ -n "$OFFICIAL_RESULTS_HUB" ]] && ARGS+=(--official-results-hub "$OFFICIAL_RESULTS_HUB")
if [[ "$PULL_OFFICIAL_RESULTS" != "true" ]]; then
    ARGS+=(--no-pull-official)
fi
[[ -n "$SAVE_ROOT" ]] && ARGS+=(--save-root "$SAVE_ROOT")
[[ -n "$SAVE_NAME" ]] && ARGS+=(--save-name "$SAVE_NAME")
[[ -n "$BUCKET_ROOT" ]] && ARGS+=(--bucket-root "$BUCKET_ROOT")
[[ -n "$WORKERS" ]] && ARGS+=(--workers "$WORKERS")
[[ -n "$GPUS" ]] && ARGS+=(--gpus "$GPUS")
[[ -n "$CPUS_PER_WORKER" ]] && ARGS+=(--cpus-per-worker "$CPUS_PER_WORKER")
[[ -n "$MEMORY_GB" ]] && ARGS+=(--memory-gb "$MEMORY_GB")
[[ -n "$WORKER_HOURS" ]] && ARGS+=(--worker-hours "$WORKER_HOURS")
[[ -n "$EVAL_WORKERS" ]] && ARGS+=(--eval-workers "$EVAL_WORKERS")

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/packages/tabarena/src:${REPO_ROOT}/packages/bencheval/src:${REPO_ROOT}/packages/tabflow/src:${TABLDM_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export TABARENA_METHOD_MODULES="${TABARENA_METHOD_MODULES:+${TABARENA_METHOD_MODULES},}tabarena_local_work.register"

exec "$PYTHON_BIN" -P "$SCRIPT_DIR/run_tabldm_local_v02.py" "${ARGS[@]}" "$@"
