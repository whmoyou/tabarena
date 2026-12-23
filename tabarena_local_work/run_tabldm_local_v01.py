r"""TabArena-v0.1 local evaluation framework for the local TabLDM model (``tabldm_local``).

The script runs the TabArena-v0.1 path on the local caches under ``shared-tools``: fit through
``TabArenaContext`` and ``TabArenaV0pt1ExperimentBundle``, then score against the complete
TabArena-v0.1 baseline leaderboard (the context always loads every official baseline; no
baseline subset is configurable). Everything that changes between runs is in the single
configuration block below: environment, caches, model source, checkpoints, passthrough
parameters, save path/name. The rest is the fixed framework.

The model is a local wrapper (``TabLDMLocalModel``) over ``TabLDMv2Classifier`` /
``TabLDMv2Regressor``; it is not registered as a TabArena method, so no existing TabArena
file changes.

Usage (from the repo root):
    python -P tabarena_local_work/run_tabldm_local_v01.py all
    python -P tabarena_local_work/run_tabldm_local_v01.py plan
    python -P tabarena_local_work/run_tabldm_local_v01.py run
    python -P tabarena_local_work/run_tabldm_local_v01.py evaluate
    python -P tabarena_local_work/run_tabldm_local_v01.py all --save-name my_run \
        --param 'enhance_options={"binary_cat_random": "all_categorical"}'
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

# =============================================================================================
# 可修改配置区: 所有运行相关默认参数集中在这里
# =============================================================================================

# ---- 1) 运行环境 ----
PYTHON_BIN: str | None = "/mnt/ai-car-miks/wanghong17/tabarena_update/.venv/bin/python"
REEXEC_IN_PYTHON_BIN = True
ENV_VARS: dict[str, str] = {
    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONUNBUFFERED": "1",
}

# ---- 2) 本地数据 / 榜单缓存 (shared-tools) ----
SHARED_TOOLS = Path("/mnt/ai-car-miks/wanghong17/shared-tools")
# 数据集与切分缓存 (OpenML root); 可用环境变量 TA_OPENML_CACHE 覆盖
OPENML_CACHE = Path(os.environ.get("TA_OPENML_CACHE") or SHARED_TOOLS / ".openml-cache")
# TabArena 榜单基线结果缓存; 可用环境变量 TABARENA_CACHE 覆盖
TABARENA_CACHE = Path(os.environ.get("TABARENA_CACHE") or SHARED_TOOLS / "tabarena-cache")
# 运行子集: full = 全部 816 个任务; lite = 每个数据集第 1 个切分 (51 个任务);
# 也可以是 TabArenaContext 的子集名 (classification / binary / multiclass / regression / ...)
SUBSET = "lite"
DATASETS: list[str] | None = None  # None = 子集内全部数据集; 也可在命令行 --datasets a,b
# 拟合协议: single = 整训练集单次拟合 (无验证, 快); official = 8 折 bag + 全量 refit (约 9 倍耗时)
PROTOCOL = "single"

# ---- 3) 模型代码与 ckpt ----
TABLDM_SRC = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm")
CKPT_DIR = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt")
CLS_CKPT = CKPT_DIR / "cls-18000.eval.ckpt"
REG_CKPT = CKPT_DIR / "reg-18000.eval.ckpt"

# ---- 4) 透传参数字典 (空 = estimator 默认) ----
PASSTHROUGH_PARAMS: dict = {}
# estimator random_state (默认 0); PASSTHROUGH_PARAMS 里显式给的 random_state 优先
RANDOM_STATE = 0

# ---- 5) 评测设置 ----
METHOD_NAME = "tabldm_local"
# 额外随机配置数; 0 = 只跑默认配置 (当前模型无搜索空间, 只支持 0)
CONFIGS_PER_METHOD = 0
# 需要输出榜单的子集标签: full = 本次运行覆盖的全部任务; 其余按子集谓词过滤
SCORE_SUBSETS = ["full", "classification", "binary", "multiclass", "regression"]

# ---- 6) 保存路径与保存名 ----
SAVE_ROOT = "/mnt/ai-car-miks/wanghong17/model_eval_result/tabarena/test_first_1222/outputs_v01"
SAVE_NAME: str | None = None  # None = f"{METHOD_NAME}_v01_{SUBSET}" (+ "_official")
# 多卡并行时把数据集按 I/N 分片 (仅 run 阶段生效; 完成后用 evaluate 阶段统一评分)
SHARD: str | None = None

# ---- 7) 本地运行资源 (None = 自动检测) ----
NUM_GPUS: int | None = None  # 0 = 强制 CPU; 1 = 单卡; None = 自动
NUM_CPUS: int | None = None
TIME_LIMIT_S: int | None = None  # 单个任务的拟合时间上限; None = 官方默认 3600 秒

# =============================================================================================
# 固定框架配置
# =============================================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SOURCES = (
    REPO_ROOT / "packages" / "tabarena" / "src",
    REPO_ROOT / "packages" / "bencheval" / "src",
    REPO_ROOT / "packages" / "tabflow" / "src",
)
RESERVED_ESTIMATOR_KEYS = frozenset({"model_path", "device", "cat_indices"})
EXPECTED_ENHANCE_DEFAULT = "binary,multiclass"


def _bootstrap_environment() -> None:
    """Set env vars, source paths, and re-exec into PYTHON_BIN."""
    for key, value in ENV_VARS.items():
        os.environ.setdefault(key, value)
    paths = [str(REPO_ROOT), *(str(p) for p in REPO_SOURCES)]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    current_pythonpath = os.environ.get("PYTHONPATH", "")
    entries = [p for p in current_pythonpath.split(os.pathsep) if p]
    prepend = [p for p in [str(REPO_ROOT), *(str(x) for x in REPO_SOURCES), str(TABLDM_SRC)] if p not in entries]
    if prepend:
        os.environ["PYTHONPATH"] = os.pathsep.join([*prepend, *entries])

    if not REEXEC_IN_PYTHON_BIN or not PYTHON_BIN:
        return
    target = Path(PYTHON_BIN).expanduser()
    if not target.is_file():
        print(f"[env] configured PYTHON_BIN not found, keeping {sys.executable}: {target}", file=sys.stderr)
        return
    if os.environ.get("_TABLDM_LOCAL_V01_REEXEC") == "1":
        return
    target_prefix = target.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() == target_prefix:
        return
    os.environ["_TABLDM_LOCAL_V01_REEXEC"] = "1"
    os.execv(str(target), [str(target), "-P", str(Path(__file__).resolve()), *sys.argv[1:]])  # noqa: S606


_bootstrap_environment()

import argparse
import ctypes
import gc
import inspect
import time
from typing import ClassVar

import numpy as np
import pandas as pd
from autogluon.core.models import AbstractModel

TABLDM_ROOT = Path(os.environ.get("TABLDM_LOCAL_SRC") or TABLDM_SRC).expanduser()
CLS_CKPT_PATH = Path(os.environ.get("TABLDM_LOCAL_CLS_CKPT") or CLS_CKPT).expanduser()
REG_CKPT_PATH = Path(os.environ.get("TABLDM_LOCAL_REG_CKPT") or REG_CKPT).expanduser()


def _ensure_tabldm_on_path() -> None:
    root = str(TABLDM_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_estimators() -> tuple[type, type]:
    _ensure_tabldm_on_path()
    from tabldm.v2 import TabLDMv2Classifier, TabLDMv2Regressor

    return TabLDMv2Classifier, TabLDMv2Regressor


class TabLDMLocalModel(AbstractModel):
    """The local TabLDM checkpoint pair wrapped as a TabArena-v0.1 AutoGluon model."""

    ag_key = "TABLDMLOCAL"
    ag_name = METHOD_NAME
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = ["binary", "multiclass", "regression"]
    default_num_gpus = 1
    minimum_num_gpus = 1
    default_resources_physical_cores_only = True
    warmup_modules: ClassVar[tuple[str, ...]] = ("torch",)

    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1, "enhance": False}

    classification_ckpt: ClassVar[str] = str(CLS_CKPT_PATH)
    regression_ckpt: ClassVar[str] = str(REG_CKPT_PATH)
    estimator_params: ClassVar[dict] = {}
    fixed_random_state: ClassVar[int] = RANDOM_STATE

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._categorical_indices: list[int] | None = None

    def _preprocess(self, X: pd.DataFrame, *, is_train: bool = False, **kwargs) -> pd.DataFrame:
        X = super()._preprocess(X, **kwargs)
        cats = X.select_dtypes(include=["category"]).columns.tolist()
        if is_train:
            self._categorical_indices = [X.columns.get_loc(c) for c in cats] or None
        if not cats:
            return X
        X = X.copy()
        for c in cats:
            X[c] = X[c].cat.codes.astype("int64")
        return X

    def _device(self, num_gpus: int) -> str:
        import torch

        return "cuda:0" if num_gpus > 0 and torch.cuda.is_available() else "cpu"

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs) -> None:
        classifier_cls, regressor_cls = _load_estimators()
        _release_memory()
        X = self.preprocess(X, y=y, is_train=True)
        params = dict(self._get_model_params())
        is_regression = self.problem_type == "regression"
        hps = {
            "model_path": self.regression_ckpt if is_regression else self.classification_ckpt,
            "device": self._device(num_gpus),
            "cat_indices": self._categorical_indices,
            "random_state": self.fixed_random_state,
            **self.estimator_params,
            **params,
        }
        if hps.get("enhance") is False:
            hps.pop("enhance_options", None)
        estimator = (regressor_cls if is_regression else classifier_cls)(**hps)
        self.model = estimator.fit(X.to_numpy(), y.to_numpy())

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs).to_numpy()
        _release_memory()
        if self.problem_type == "regression":
            return self.model.predict(X)
        proba = self.model.predict_proba(X)
        classes = np.asarray(self.model.classes_, dtype=int)
        if len(classes) != self.num_classes or not np.array_equal(classes, np.arange(self.num_classes)):
            full = np.zeros((proba.shape[0], self.num_classes), dtype=proba.dtype)
            full[:, classes] = proba
            proba = full
        return self._convert_proba_to_unified_form(proba)

    def reduce_memory_size(
        self, remove_fit: bool = True, remove_info: bool = False, requires_save: bool = True, **kwargs
    ) -> None:
        super().reduce_memory_size(
            remove_fit=remove_fit, remove_info=remove_info, requires_save=requires_save, **kwargs
        )
        _release_memory()

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    def _get_default_auxiliary_params(self) -> dict:
        params = super()._get_default_auxiliary_params()
        params.update({"valid_raw_types": ["int", "float", "category"]})
        return params

    @classmethod
    def supported_problem_types(cls) -> list[str]:
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls):
        from tabarena.utils.config_utils import ConfigGenerator

        return ConfigGenerator(search_space={}, model_cls=cls, manual_configs=[{}])


def _release_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _parse_pairs(pairs: list[str] | None) -> dict:
    options: dict = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        key = key.strip()
        if not sep or not key:
            raise SystemExit(f"--param expects KEY=VALUE, got {pair!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if key == "enhance_options" and isinstance(value, dict) and isinstance(options.get(key), dict):
            options[key] = {**options[key], **value}
        else:
            options[key] = value
    return options


def _merge_params(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if key == "enhance_options" and isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _validate_params(params: dict) -> dict:
    estimator_cls, _ = _load_estimators()
    signature = inspect.signature(estimator_cls.__init__)
    known = set(signature.parameters) - {"self"}
    reserved = sorted(set(params) & RESERVED_ESTIMATOR_KEYS)
    if reserved:
        raise SystemExit(
            f"PASSTHROUGH_PARAMS/--param must not set {reserved}; configure checkpoints in the config block."
        )
    unknown = sorted(set(params) - known)
    if unknown:
        raise SystemExit(f"Unknown estimator parameter(s): {unknown}. Known keys: {sorted(known)}")
    default_enhance = signature.parameters["enhance"].default
    if "enhance" not in params and default_enhance != EXPECTED_ENHANCE_DEFAULT:
        raise SystemExit(
            f"enhance default is {default_enhance!r}, expected {EXPECTED_ENHANCE_DEFAULT!r} in {TABLDM_ROOT}. "
            "Pass 'enhance' explicitly through PASSTHROUGH_PARAMS/--param to override."
        )
    if "enhance" in params or "enhance_options" in params:
        from tabldm.v2._sklearn.enhance import EnhanceConfig

        enhance = params.get("enhance", default_enhance)
        enhance_options = params.get("enhance_options")
        try:
            config = EnhanceConfig.from_params(enhance, enhance_options)
        except ValueError as exc:
            raise SystemExit(f"Invalid enhance / enhance_options rejected by the model line: {exc}") from exc
        print(
            f"[enhance] enhance={enhance!r} arms={sorted(config.arms)} binary={config.binary} "
            f"binary_cat_random={config.binary_cat_random} regression={config.regression}"
        )
    return params


def _parse_datasets(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise SystemExit(f"--datasets expects a comma-separated list; got {value!r}.")
    return names


def _parse_shard(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    parts = value.split("/")
    if len(parts) != 2 or not all(part.strip().isdigit() for part in parts):
        raise SystemExit(f"--shard expects I/N, e.g. 0/2; got {value!r}.")
    index, n_shards = (int(part) for part in parts)
    if n_shards < 1 or not 0 <= index < n_shards:
        raise SystemExit(f"--shard {value!r}: need 0 <= I < N and N >= 1.")
    return index, n_shards


def _run_name(settings: dict) -> str:
    if settings["save_name"]:
        return settings["save_name"]
    name = f"{METHOD_NAME}_v01_{settings['subset']}"
    if settings["protocol"] == "official":
        name += "_official"
    return name


def _cache_config(settings: dict):
    from tabarena.caching import CacheConfig

    return CacheConfig(
        openml=Path(settings["openml_cache"]).expanduser(),
        tabarena=Path(settings["tabarena_cache"]).expanduser(),
    )


def _make_context(settings: dict):
    from tabarena.contexts import TabArenaContext

    return TabArenaContext(cache_config=_cache_config(settings))


def _scope_kwargs(settings: dict) -> dict:
    subset = settings["subset"]
    if subset in (None, "", "full"):
        return {}
    return {"subset": subset}


def _resolve_scope(context, settings: dict, *, sharded: bool):
    scope_kwargs = _scope_kwargs(settings)
    scoped = context.task_metadata_collection.subset_tasks(None, **scope_kwargs)
    dataset_filter = settings["datasets"]
    if dataset_filter is not None:
        available = set(context.task_metadata_collection.dataset_names())
        missing = [name for name in dataset_filter if name not in available]
        if missing:
            near = [name for name in sorted(available) if any(m in name.lower() for m in (x.lower() for x in missing))]
            raise SystemExit(f"--datasets: not in this task set: {missing}. Close matches: {near[:10]}")
        scoped = scoped.subset_tasks(None, dataset_names=dataset_filter)
    shard_names: list[str] | None = None
    shard = _parse_shard(settings["shard"]) if sharded else None
    if shard is not None:
        index, n_shards = shard
        names = sorted(scoped.dataset_names())
        shard_names = names[index::n_shards]
        scoped = scoped.subset_tasks(None, dataset_names=shard_names)
        print(f"[shard] {index}/{n_shards}: {len(shard_names)} of {len(names)} dataset(s)")
    return scoped, shard, shard_names, dataset_filter


def _configure_model(settings: dict) -> None:
    TabLDMLocalModel.estimator_params = copy.deepcopy(settings["params"])
    TabLDMLocalModel.fixed_random_state = settings["random_state"]
    TabLDMLocalModel.classification_ckpt = str(Path(settings["cls_ckpt"]).expanduser().resolve())
    TabLDMLocalModel.regression_ckpt = str(Path(settings["reg_ckpt"]).expanduser().resolve())


def _check_required_checkpoints(scoped, settings: dict, *, eval_only: bool) -> None:
    if eval_only:
        return
    problem_types = {t.problem_type for t in scoped}
    needed = {}
    if problem_types & {"binary", "multiclass"}:
        needed["classification"] = Path(settings["cls_ckpt"])
    if "regression" in problem_types:
        needed["regression"] = Path(settings["reg_ckpt"])
    for label, ckpt in needed.items():
        if not ckpt.is_file():
            raise SystemExit(f"{label} checkpoint not found: {ckpt}\nPass --{label}-ckpt or set the config block.")


def _build_experiments(settings: dict):
    from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle

    if settings["configs"] != 0:
        raise SystemExit("--configs: only 0 (default config only) is supported; the model has no search space.")
    bundle = TabArenaV0pt1ExperimentBundle(
        models=[(TabLDMLocalModel.config_generator(), 0)],
        outer_experiments=settings["protocol"] == "single",
    )
    return bundle.build_experiments(
        time_limit=settings["time_limit_s"],
        num_cpus=settings["num_cpus"],
        num_gpus=settings["num_gpus"],
    )


def _stage_plan(settings: dict, output_dir: Path) -> None:
    context = _make_context(settings)
    scoped, _, _, _ = _resolve_scope(context, settings, sharded=False)
    if len(scoped) == 0:
        raise SystemExit(f"Scope {settings['subset']!r} resolved to 0 tasks.")
    _check_required_checkpoints(scoped, settings, eval_only=False)
    experiments = _build_experiments(settings)
    print(f"[plan] run name    : {_run_name(settings)}")
    print(f"[plan] output dir  : {output_dir}")
    print(f"[plan] subset      : {settings['subset']}")
    print(f"[plan] protocol    : {settings['protocol']}")
    print(f"[plan] datasets    : {len(scoped.dataset_names())} -> {sorted(scoped.dataset_names())}")
    print(f"[plan] tasks       : {len(scoped)}")
    print(f"[plan] experiments : {[exp.name for exp in experiments]}")
    print(f"[plan] estimator   : {settings['params'] if settings['params'] else '{} (estimator defaults)'}")


def _stage_run(settings: dict, output_dir: Path, *, eval_only: bool = False):
    """Run or load the fit results. Returns ``(context, sharded)``."""
    context = _make_context(settings)
    sharded = not eval_only and bool(settings["shard"])
    scoped, shard, shard_names, dataset_filter = _resolve_scope(context, settings, sharded=sharded)
    if len(scoped) == 0:
        raise SystemExit(f"Scope {settings['subset']!r} resolved to 0 tasks.")
    _check_required_checkpoints(scoped, settings, eval_only=eval_only)
    experiments = _build_experiments(settings)
    expname = output_dir / "experiments"
    expname.mkdir(parents=True, exist_ok=True)

    scope_kwargs = _scope_kwargs(settings)
    run_kwargs: dict = {"expname": str(expname), "new_result_prefix": "[New] ", "debug_mode": True}
    if "subset" in scope_kwargs:
        run_kwargs["subset"] = scope_kwargs.pop("subset")
    if shard_names is not None or dataset_filter is not None:
        scope_kwargs["dataset_names"] = sorted(scoped.dataset_names())
    if scope_kwargs:
        run_kwargs["build_kwargs"] = scope_kwargs
    if eval_only:
        run_kwargs["cache_mode"] = "only"

    t0 = time.time()
    fit_results = context.build_and_run_jobs(experiments, **run_kwargs)
    if eval_only:
        print(f"[{time.time() - t0:6.1f}s] loaded {len(fit_results)} cached result(s) from {expname}")
        if not fit_results:
            raise SystemExit(f"No cached results under {expname}; run the run stage first.")
    else:
        print(f"[{time.time() - t0:6.1f}s] fit finished ({len(fit_results)} result(s)); results in {expname}")

    if shard is not None:
        print(
            f"\n[shard] {shard[0]}/{shard[1]} finished: {len(fit_results)} split(s) written to {expname}.\n"
            "[shard] When every shard is done, score with one pass: run the evaluate stage."
        )
        return context, True
    return context, False


def _score(context, settings: dict, output_dir: Path) -> None:
    eval_dir = output_dir / "eval"
    pattern = f"{METHOD_NAME}|{TabLDMLocalModel.ag_key}"
    summary = []
    for label in settings["score_subsets"]:
        subset = None if label == "full" else [label]
        if subset is not None and len(context.task_metadata_collection.subset_tasks(None, subset=subset)) == 0:
            print(f"[skip] subset {label!r}: this run covered none of its tasks")
            continue
        out = eval_dir / "subsets" / label
        leaderboard, results = context.compare(
            output_dir=str(out), subset=subset, only_valid_tasks=True, return_results=True
        )
        print(f"[evaluate] subset {label!r}: leaderboard in {out}")

        ours = leaderboard[leaderboard["method"].astype(str).str.contains(pattern, case=False, na=False)]
        result_col = "ta_name" if "ta_name" in results.columns else "method"
        ours_results = results[results[result_col].astype(str).str.contains(pattern, case=False, na=False)]
        if ours.empty:
            raise SystemExit(
                f"No leaderboard row matched {pattern!r} in subset {label!r}. "
                f"Rows seen: {leaderboard['method'].head(20).tolist()}"
            )
        row = ours.iloc[0]
        summary.append(
            {
                "subset": label,
                "datasets": ours_results["dataset"].nunique(),
                "splits": len(ours_results),
                "field": len(leaderboard),
                "rank": float(row["rank"]) if "rank" in ours.columns else float("nan"),
                "elo": float(row["elo"]) if "elo" in ours.columns else float("nan"),
                "winrate": float(row["winrate"]) if "winrate" in ours.columns else float("nan"),
                "improvability": float(row["improvability"]) if "improvability" in ours.columns else float("nan"),
                "time_train_s": float(row["time_train_s"]) if "time_train_s" in ours.columns else float("nan"),
            }
        )
        print(f"\n=== {METHOD_NAME} · {label} ===")
        cols = [
            c
            for c in ["method", "elo", "rank", "winrate", "improvability", "time_train_s", "time_infer_s"]
            if c in ours.columns
        ]
        print(ours[cols].to_markdown(index=False))
        if len(ours_results):
            per_task = ours_results.groupby("dataset", as_index=False).agg(
                metric_error=("metric_error", "mean"),
                time_train_s=("time_train_s", "mean"),
                n_splits=("fold", "count"),
            )
            print(per_task.to_markdown(index=False))
        leaderboard.to_csv(output_dir / f"leaderboard_{label}.csv", index=False)
        ours.to_csv(output_dir / f"leaderboard_{label}_ours.csv", index=False)

    if not summary:
        raise SystemExit("No subset had results for this run.")
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    print(f"\n=== {METHOD_NAME} across subsets ===")
    print(summary_df.to_markdown(index=False))
    print(f"\nCSVs and figures under {eval_dir}/subsets/<subset>/")


def _settings_from_args(args: argparse.Namespace) -> dict:
    global TABLDM_ROOT
    tabldm_src = args.tabldm_src if args.tabldm_src else str(TABLDM_ROOT)
    if Path(tabldm_src).expanduser() != TABLDM_ROOT:
        TABLDM_ROOT = Path(tabldm_src).expanduser()
        if str(TABLDM_ROOT) not in sys.path:
            sys.path.insert(0, str(TABLDM_ROOT))
    datasets = _parse_datasets(args.datasets) if args.datasets is not None else DATASETS
    params = copy.deepcopy(PASSTHROUGH_PARAMS)
    if args.params_json is not None:
        try:
            parsed_json = json.loads(args.params_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--params-json is not valid JSON: {exc}") from exc
        if not isinstance(parsed_json, dict):
            raise SystemExit("--params-json must be a JSON object.")
        params = _merge_params(params, parsed_json)
    params = _merge_params(params, _parse_pairs(args.param))
    params = _validate_params(params)
    score_subsets = (
        [part.strip() for part in args.score_subsets.split(",") if part.strip()]
        if args.score_subsets
        else list(SCORE_SUBSETS)
    )
    return {
        "openml_cache": args.openml_cache if args.openml_cache else OPENML_CACHE,
        "tabarena_cache": args.tabarena_cache if args.tabarena_cache else TABARENA_CACHE,
        "subset": args.subset or SUBSET,
        "datasets": datasets,
        "protocol": args.protocol or PROTOCOL,
        "tabldm_src": tabldm_src,
        "cls_ckpt": args.cls_ckpt if args.cls_ckpt else str(CLS_CKPT_PATH),
        "reg_ckpt": args.reg_ckpt if args.reg_ckpt else str(REG_CKPT_PATH),
        "params": params,
        "random_state": args.random_state if args.random_state is not None else RANDOM_STATE,
        "configs": args.configs if args.configs is not None else CONFIGS_PER_METHOD,
        "score_subsets": score_subsets,
        "save_root": Path(args.save_root) if args.save_root else SAVE_ROOT,
        "save_name": args.save_name if args.save_name is not None else SAVE_NAME,
        "shard": args.shard if args.shard is not None else SHARD,
        "num_gpus": args.num_gpus if args.num_gpus is not None else NUM_GPUS,
        "num_cpus": args.num_cpus if args.num_cpus is not None else NUM_CPUS,
        "time_limit_s": args.time_limit_s if args.time_limit_s is not None else TIME_LIMIT_S,
        "env": _parse_pairs(args.env),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "plan", "run", "evaluate"],
        help="stage to run (default: all = run -> evaluate)",
    )
    parser.add_argument("--openml-cache", default=None, help="OpenML dataset/split cache directory")
    parser.add_argument("--tabarena-cache", default=None, help="TabArena baseline results cache directory")
    parser.add_argument("--subset", default=None, help="full / lite / a TabArenaContext subset name")
    parser.add_argument("--datasets", default=None, metavar="A,B", help="comma-separated datasets to restrict to")
    parser.add_argument("--protocol", default=None, choices=["single", "official"])
    parser.add_argument("--tabldm-src", default=None, help="directory containing the tabldm package")
    parser.add_argument("--cls-ckpt", default=None, help="classification checkpoint")
    parser.add_argument("--reg-ckpt", default=None, help="regression checkpoint")
    parser.add_argument(
        "--params-json",
        default=None,
        metavar="JSON",
        help="estimator passthrough dict as a JSON object, e.g. '{\"random_state\": 0}'",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="override one estimator parameter; repeatable and JSON-parsed",
    )
    parser.add_argument("--random-state", type=int, default=None, help="estimator random_state (default: 0)")
    parser.add_argument("--configs", type=int, default=None, help="extra random configs (only 0 is supported)")
    parser.add_argument(
        "--score-subsets",
        default=None,
        help="comma-separated leaderboard subset labels (default: full,classification,binary,multiclass,regression)",
    )
    parser.add_argument("--save-root", default=None)
    parser.add_argument("--save-name", default=None)
    parser.add_argument("--shard", default=None, metavar="I/N", help="fit only dataset i of N (run stage)")
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--num-cpus", type=int, default=None)
    parser.add_argument("--time-limit-s", type=int, default=None)
    parser.add_argument("--env", action="append", default=None, metavar="KEY=VALUE", help="set an env var for this run")
    args = parser.parse_args()

    settings = _settings_from_args(args)
    for key, value in settings["env"].items():
        os.environ[str(key)] = str(value)
    TABLDM_ROOT = Path(settings["tabldm_src"]).expanduser()
    CLS_CKPT_PATH = Path(settings["cls_ckpt"]).expanduser()
    REG_CKPT_PATH = Path(settings["reg_ckpt"]).expanduser()
    if str(TABLDM_ROOT) not in sys.path:
        sys.path.insert(0, str(TABLDM_ROOT))
    if not (TABLDM_ROOT / "tabldm" / "v2" / "_sklearn" / "estimators.py").is_file():
        raise SystemExit(f"tabldm.v2 not found under {TABLDM_ROOT}; set TABLDM_SRC/--tabldm-src.")
    _configure_model(settings)

    output_dir = Path(settings["save_root"]) / _run_name(settings)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[env]    python           : {sys.executable}")
    print(f"[cache]  datasets (openml): {settings['openml_cache']}")
    print(f"[cache]  baselines        : {settings['tabarena_cache']}")
    print(f"[model]  source           : {TABLDM_ROOT}")
    print(f"[ckpt]   classification   : {CLS_CKPT_PATH}")
    print(f"[ckpt]   regression       : {REG_CKPT_PATH}")
    print(f"[eval]   method           : {METHOD_NAME}; subset={settings['subset']}; protocol={settings['protocol']}")
    print(f"[params] estimator        : {settings['params'] if settings['params'] else '{} (estimator defaults)'}")
    print(f"[save]   output           : {output_dir}")

    stage = args.stage
    if stage == "plan":
        _stage_plan(settings, output_dir)
        return
    if stage == "evaluate":
        context, _ = _stage_run(settings, output_dir, eval_only=True)
        _score(context, settings, output_dir)
        return
    context, sharded = _stage_run(settings, output_dir, eval_only=False)
    if sharded:
        return
    if stage == "all":
        _score(context, settings, output_dir)


if __name__ == "__main__":
    main()
