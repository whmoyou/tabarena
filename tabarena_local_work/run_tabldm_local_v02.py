r"""TabArena-v0.2 evaluation framework for the local TabLDM model (``tabldm_local``).

The script runs the full TabArena-v0.2 path: certify (optional), plan, prepare, local run through
tabflow, pack/upload into a local results bucket, evaluation, and a leaderboard (CSV + figure).
Everything that changes between runs is in the single configuration block below:
environment, release, model source, checkpoints, passthrough parameters, save path/name, and
the official results source. Evaluation always reads the complete TabArena-v0.2 leaderboard
roster (the 22 methods of the arena ledger) from the official results bucket, plus tabldm_local.
The rest is the fixed framework.

The method is registered externally as ``tabldm_local`` through
``TABARENA_METHOD_MODULES=tabarena_local_work.register``, so no existing TabArena file changes.

Usage (from the repo root):
    python -P tabarena_local_work/run_tabldm_local_v02.py all
    python -P tabarena_local_work/run_tabldm_local_v02.py plan
    python -P tabarena_local_work/run_tabldm_local_v02.py run
    python -P tabarena_local_work/run_tabldm_local_v02.py evaluate
    python -P tabarena_local_work/run_tabldm_local_v02.py certify
    python -P tabarena_local_work/run_tabldm_local_v02.py all --save-name my_run \
        --param 'enhance_options={"binary_cat_random": "all_categorical"}'
"""

from __future__ import annotations

import copy
import json
import os
import shutil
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

# ---- 2) Release / 数据 ----
RELEASE = "TabArena-v0.2-dev-hub@2026.12.0-rc8"
# 可选: 本地 release 文件夹 (设置后作为 DATA_FOUNDRY_RELEASE_STORE); None 使用默认 Data Foundry store。
RELEASE_STORE: str | None = None
SUBSET = "core"  # full / core / lite; core 是 TabArena-v0.2 正式 leaderboard 的子集
DATASETS: list[str] | None = None  # None = subset 内全部数据集; 也可在命令行 --datasets a,b

# ---- 3) 模型代码与 ckpt ----
TABLDM_SRC = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm")
CKPT_DIR = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt")
CLS_CKPT = CKPT_DIR / "cls-18000.eval.ckpt"
REG_CKPT = CKPT_DIR / "reg-18000.eval.ckpt"

# ---- 4) 透传参数字典 (空 = estimator 默认; AutoGluon seed 由 v0.2 seed 流程注入) ----
PASSTHROUGH_PARAMS: dict = {}

# ---- 5) 评测设置 ----
METHOD_NAME = "tabldm_local"
CONFIGS_PER_METHOD = 1
STUDY = ""  # "" = TabArena 正式 leaderboard 协议; 非空 (如 "smoke") = study 协议
CERTIFY_TIER = "fast"
CERTIFY_FIT_BUDGET_S: float | None = None
# 证书目录; 空截止字符串 "" 表示没有证书时拒绝 plan。默认填一个理由允许本地先跑。
CERTIFICATE_DIR = Path(__file__).resolve().parent / "certificates"
UNCERTIFIED_REASON = "local tabldm_local evaluation run (certify not completed)"
# 榜单参考项 (用于 imputation/Elo 锚定); None = 官方配置的参考项 ("XGBoost (default)")
REFERENCE_ENTRY: str | None = None
MAX_IMPUTED_SHARE: float | None = None
MAX_FAILED_SHARE_OF_DATASET: float | None = None

# 官方 v0.2 榜单的完整选手名单来自 TabArenaV0pt2Alpha / LEDGER (22 个方法)。
# 官方结果保存在 Hugging Face storage bucket; 评估前会被拉取到 BUCKET_ROOT 中。
OFFICIAL_RESULTS_HUB = "LennartPurucker/TabArena-v0.2-results"
PULL_OFFICIAL_RESULTS = True

# ---- 6) 保存路径与保存名 ----
SAVE_ROOT = Path(__file__).resolve().parent / "outputs_v02"
SAVE_NAME: str | None = None  # None = f"{METHOD_NAME}_v02_{SUBSET}" (+ "_{STUDY}")
# 可选: 已有 results bucket 文件夹 (例如官方结果副本); None = 本地 <output_dir>/bucket
BUCKET_ROOT: Path | None = None

# ---- 7) 本地运行资源 ----
WORKERS = 1
GPUS_PER_WORKER = 1  # 无 GPU 的机器测试时设 0
CPUS_PER_WORKER = 16
MEMORY_GB = 64
WORKER_HOURS = 24.0
EVAL_WORKERS = 1

# =============================================================================================
# 固定框架配置
# =============================================================================================
ARENA = "tabarena-v0.2"
REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SOURCES = (
    REPO_ROOT / "packages" / "tabarena" / "src",
    REPO_ROOT / "packages" / "bencheval" / "src",
    REPO_ROOT / "packages" / "tabflow" / "src",
)
DEFAULT_CONFIG: dict = {}
RESERVED_ESTIMATOR_KEYS = frozenset({"model_path", "device", "cat_indices"})


def _bootstrap_environment() -> None:
    """Set env vars, source paths, method module registration, and re-exec into PYTHON_BIN."""
    for key, value in ENV_VARS.items():
        os.environ.setdefault(key, value)
    if RELEASE_STORE:
        os.environ.setdefault("DATA_FOUNDRY_RELEASE_STORE", str(RELEASE_STORE))
    paths = [str(REPO_ROOT), *(str(p) for p in REPO_SOURCES)]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    current_pythonpath = os.environ.get("PYTHONPATH", "")
    entries = [p for p in current_pythonpath.split(os.pathsep) if p]
    prepend = [p for p in [str(REPO_ROOT), *(str(x) for x in REPO_SOURCES), str(TABLDM_SRC)] if p not in entries]
    if prepend:
        os.environ["PYTHONPATH"] = os.pathsep.join([*prepend, *entries])
    modules = [m.strip() for m in os.environ.get("TABARENA_METHOD_MODULES", "").split(",") if m.strip()]
    if "tabarena_local_work.register" not in modules:
        modules.append("tabarena_local_work.register")
        os.environ["TABARENA_METHOD_MODULES"] = ",".join(modules)

    if not REEXEC_IN_PYTHON_BIN or not PYTHON_BIN:
        return
    target = Path(PYTHON_BIN).expanduser()
    if not target.is_file():
        print(f"[env] configured PYTHON_BIN not found, keeping {sys.executable}: {target}", file=sys.stderr)
        return
    if os.environ.get("_TABLDM_LOCAL_V02_REEXEC") == "1":
        return
    target_prefix = target.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() == target_prefix:
        return
    os.environ["_TABLDM_LOCAL_V02_REEXEC"] = "1"
    os.execv(str(target), [str(target), "-P", str(Path(__file__).resolve()), *sys.argv[1:]])  # noqa: S606


_bootstrap_environment()

import argparse
import ctypes
import gc
import inspect
from typing import ClassVar

import numpy as np
import pandas as pd


def _configured_path(env_name: str, default: Path) -> Path:
    raw = os.environ.get(env_name)
    return Path(raw).expanduser() if raw else default


TABLDM_ROOT = _configured_path("TABLDM_LOCAL_SRC", TABLDM_SRC)
CLS_CKPT_PATH = _configured_path("TABLDM_LOCAL_CLS_CKPT", CLS_CKPT)
REG_CKPT_PATH = _configured_path("TABLDM_LOCAL_REG_CKPT", REG_CKPT)


def _env_params() -> dict:
    raw = os.environ.get("TABLDM_LOCAL_PARAMS")
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            return parsed
    return copy.deepcopy(PASSTHROUGH_PARAMS)


def _ensure_tabldm_on_path() -> None:
    root = str(TABLDM_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_estimators() -> tuple[type, type]:
    _ensure_tabldm_on_path()
    from tabldm.v2 import TabLDMv2Classifier, TabLDMv2Regressor

    return TabLDMv2Classifier, TabLDMv2Regressor


from autogluon.core.models import AbstractModel


class TabLDMLocalModel(AbstractModel):
    """The local TabLDM checkpoint pair wrapped as a TabArena-v0.2 AutoGluon model."""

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
    estimator_params: ClassVar[dict] = _env_params()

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


def _release_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _configure_method(params: dict) -> None:
    TabLDMLocalModel.estimator_params = copy.deepcopy(params)
    TabLDMLocalModel.classification_ckpt = str(CLS_CKPT_PATH.expanduser().resolve())
    TabLDMLocalModel.regression_ckpt = str(REG_CKPT_PATH.expanduser().resolve())


def register_tabldm_local(params: dict | None = None) -> None:
    from tabarena.method import MethodEntry, register_method

    _configure_method(_env_params() if params is None else params)
    register_method(
        MethodEntry(name=METHOD_NAME, cls=TabLDMLocalModel, configs=(DEFAULT_CONFIG,)),
        replace=True,
    )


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
    if "enhance" not in params and default_enhance != "binary,multiclass":
        raise SystemExit(
            f"enhance default is {default_enhance!r}, expected 'binary,multiclass' in {TABLDM_ROOT}. "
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


# --------------------------------------------------------------------------------------- helpers


def _parse_datasets(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise SystemExit(f"--datasets expects a comma-separated list; got {value!r}.")
    return names


def _run_name(settings: dict) -> str:
    if settings["save_name"]:
        return settings["save_name"]
    name = f"{METHOD_NAME}_v02_{settings['subset']}"
    if settings["study"]:
        name += f"_{settings['study']}"
    return name


def _official_methods() -> list[str]:
    from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha

    return list(TabArenaV0pt2Alpha.roster)


def _make_context(settings: dict, counts: dict[str, int] | None = None):
    from tabarena.contexts import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha

    n_configs = dict(TabArenaV0pt2Alpha.configs())
    n_configs.update(counts or {})
    n_configs.setdefault(METHOD_NAME, settings["configs"])
    return TabArenaV0pt2Context(
        settings["release"],
        store=settings["release_store"],
        n_configs=n_configs,
        certificates=settings["certificate_dir"],
    )


def _plan_batch(settings: dict):
    register_tabldm_local(settings["params"])
    context = _make_context(settings)
    methods = [METHOD_NAME]
    configs = {METHOD_NAME: settings["configs"]}
    reason = settings["uncertified_reason"] or None
    kwargs = dict(
        subset=settings["subset"],
        datasets=settings["datasets"],
        configs=configs,
        uncertified=reason,
    )
    if settings["study"]:
        batch = context.plan_study(settings["study"], methods, **kwargs)
    else:
        batch = context.plan(methods, **kwargs)
    return batch


def _stage_certify(settings: dict, output_dir: Path) -> None:
    register_tabldm_local(settings["params"])
    from tabarena.certify import certify

    cert_dir = Path(settings["certificate_dir"])
    cert_dir.mkdir(parents=True, exist_ok=True)

    def progress(result) -> None:
        print(f"  {result.status:<8} {result.kind:<8} {result.name}  [{result.seconds:,.0f} s]", flush=True)

    print(f"[certify] {METHOD_NAME} tier={settings['certify_tier']} -> {cert_dir}")
    certificate = certify(
        METHOD_NAME,
        tier=settings["certify_tier"],
        out=cert_dir,
        work=output_dir / "certify_work",
        fit_budget_s=settings["certify_fit_budget_s"],
        progress=progress,
    )
    print(f"[certify] key={certificate.key} passed={certificate.passed(settings['certify_tier'])}")
    if not certificate.passed(settings["certify_tier"]):
        raise SystemExit(f"certify failed: {certificate.failing(settings['certify_tier'])}")


def _stage_plan(settings: dict, output_dir: Path) -> None:
    from tabflow.store import RunStore

    run_store = output_dir / "run"
    batch = _plan_batch(settings)
    if not batch.items:
        raise SystemExit("The plan resolved to 0 work items.")
    store = RunStore.open(str(run_store))
    try:
        store.save_batch(batch)
    except FileExistsError as exc:
        raise SystemExit(f"{run_store} already holds another batch; use another --save-name or remove it.") from exc
    print(f"[plan] {len(batch.items)} items into {run_store}")
    by_method = {}
    for item in batch.items:
        by_method[item.method] = by_method.get(item.method, 0) + 1
    for method, count in sorted(by_method.items()):
        print(f"  {method}: {count} items")
    for method, reason in batch.uncertified.items():
        print(f"  uncertified {method}: {reason}")


def _stage_prepare(settings: dict, output_dir: Path) -> None:
    from tabarena.run import prepare
    from tabflow.store import RunStore

    register_tabldm_local(settings["params"])
    run_store = output_dir / "run"
    batch = RunStore.open(str(run_store)).batch()
    mirror = output_dir / "mirror"
    print(f"[prepare] mirror -> {mirror}")
    fetched = prepare(batch, mirror)
    print(f"[prepare] ready; {len(fetched)} feature cache entries fetched")


def _stage_run(settings: dict, output_dir: Path) -> None:
    from tabflow.cli import main as tabflow_main
    from tabflow.store import RunStore

    run_store = output_dir / "run"
    if not (run_store / "batch.json").is_file():
        raise SystemExit(f"No planned batch at {run_store}; run the plan stage first.")
    batch = RunStore.open(str(run_store)).batch()
    mirror = output_dir / "mirror"
    methods = sorted({item.method for item in batch.items})
    launch_dir = output_dir / "launches"
    command = [
        "launch",
        "--store",
        str(run_store),
        "--backend",
        "local",
        "--workers",
        str(settings["workers"]),
        "--cpus",
        str(settings["cpus_per_worker"]),
        "--memory-gb",
        str(settings["memory_gb"]),
        "--gpus",
        str(settings["gpus_per_worker"]),
        "--hours",
        str(settings["worker_hours"]),
        "--folder",
        str(launch_dir),
    ]
    if mirror.is_dir():
        command += ["--mirror", str(mirror)]
    for method in methods:
        command += ["--method", method]
    print(f"[run] {' '.join(command)}")
    code = tabflow_main(command)
    if code:
        raise SystemExit(f"tabflow launch failed with exit code {code}")
    print(f"[run] finished; results in {run_store / 'items'}")


def _planned_subset(context, subset_name: str, planned_names: set[str]):
    from tabarena.contexts.tabarena_v0pt2 import Subset

    base = context.subset(subset_name)

    def tasks(spec) -> bool:
        return base.tasks(spec) and spec.name in planned_names

    return Subset(f"{subset_name}[planned]", tasks=tasks, splits=base.splits, published=base.published)


def _evaluation_settings(settings: dict):
    import dataclasses

    from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings
    from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha

    official = TabArenaV0pt2Alpha.evaluation()
    changes = {}
    if settings["reference_entry"] is not None:
        changes["reference"] = (settings["reference_entry"],)
    if settings["max_imputed_share"] is not None:
        changes["max_imputed_share"] = settings["max_imputed_share"]
    if settings["max_failed_share_of_dataset"] is not None:
        changes["max_failed_share_of_dataset"] = settings["max_failed_share_of_dataset"]
    if not changes:
        return official
    return dataclasses.replace(official, **changes) if isinstance(official, EvaluationSettings) else official


def _has_live_upload(store, method: str) -> bool:
    try:
        store.live(method)
    except FileNotFoundError:
        return False
    return True


def _ensure_official_results(settings: dict, bucket: Path) -> None:
    """Make the full official v0.2 roster readable in ``bucket`` by pulling the official results if needed."""
    from tabarena.store import ResultStore
    from tabarena.store.cli import main as store_cli

    store = ResultStore(bucket, ARENA)
    missing = [method for method in _official_methods() if not _has_live_upload(store, method)]
    if not missing:
        return
    hub = settings["official_results_hub"]
    if not (settings["pull_official_results"] and hub):
        print(
            f"[official] {len(missing)} official method(s) have no results in {bucket}; "
            "the leaderboard will omit them. Set OFFICIAL_RESULTS_HUB/PULL_OFFICIAL_RESULTS or BUCKET_ROOT."
        )
        return
    print(f"[official] pulling official v0.2 results ({hub}) into {bucket} for {len(missing)} missing method(s)")
    try:
        code = store_cli(
            [
                "pull",
                "--hub",
                hub,
                "--arena",
                ARENA,
                "--out",
                str(bucket),
            ]
        )
    except Exception as exc:  # network/auth error should not hide the local result
        print(f"[official] pull failed: {type(exc).__name__}: {exc}")
        return
    if code:
        print(f"[official] pull exited with code {code}; official methods may be missing")
        return
    still = [method for method in _official_methods() if not _has_live_upload(ResultStore(bucket, ARENA), method)]
    if still:
        print(f"[official] still missing {len(still)} official method(s): {still[:5]}")


def _stage_evaluate(settings: dict, output_dir: Path) -> None:
    from tabarena.store import ResultStore
    from tabarena.store.cli import main as store_cli
    from tabarena.store.pack import pack, write_split_references
    from tabflow.store import RunStore

    register_tabldm_local(settings["params"])
    run_store = output_dir / "run"
    batch = RunStore.open(str(run_store)).batch()
    methods = sorted({item.method for item in batch.items})
    counts: dict[str, int] = {}
    for item in batch.items:
        counts[item.method] = max(counts.get(item.method, 0), item.config + 1)
    planned_names = {item.task.name for item in batch.items}

    bucket = Path(settings["bucket_root"]) if settings["bucket_root"] else output_dir / "bucket"
    bucket.mkdir(parents=True, exist_ok=True)
    packs = output_dir / "packs"
    packs.mkdir(parents=True, exist_ok=True)

    uploaded = []
    for method in methods:
        if not any((run_store / "items" / method).rglob("record.json")):
            print(f"[evaluate] skip {method}: no record in {run_store / 'items' / method}")
            continue
        pack_dir = packs / method
        shutil.rmtree(pack_dir, ignore_errors=True)
        manifest = pack(run_store / "items", pack_dir, method=method, study=settings["study"])
        print(f"[pack] {method}: {manifest['records']} records, {manifest['ok']} ok, {len(manifest['files'])} files")
        code = store_cli(
            [
                "upload",
                "--run",
                str(pack_dir),
                "--arena",
                ARENA,
                "--method",
                method,
                "--root",
                str(bucket),
                "--no-dry-run",
            ]
        )
        if code:
            raise SystemExit(f"upload failed for {method} with exit code {code}")
        uploaded.append(method)

    if not uploaded:
        raise SystemExit("No method has a finished record; nothing to evaluate.")

    # Write only the reference files of the planned splits.
    from data_foundry.release import get_release

    released = get_release(settings["release"], store=settings["release_store"])
    split_keys = set()
    for item in batch.items:
        task = released.task(item.task.name)
        split_keys.add((settings["release"], item.task.name, task.fit_key, item.repeat, item.fold))
    written = write_split_references(sorted(split_keys), bucket)
    print(f"[references] {written} reference file(s) written below {bucket}")

    if not settings["study"]:
        _ensure_official_results(settings, bucket)
    context = _make_context(settings, counts=counts)
    if settings["study"]:
        context = context.of_study(settings["study"], n_configs=counts)
        store = ResultStore(bucket, ARENA).of_study(settings["study"])
    else:
        store = ResultStore(bucket, ARENA)
    subset_obj = _planned_subset(context, settings["subset"], planned_names)

    eval_settings = _evaluation_settings(settings)
    evaluation_methods = list(uploaded)
    if not settings["study"]:
        evaluation_methods = list(dict.fromkeys([*_official_methods(), *evaluation_methods]))
    evaluation = context.evaluate(
        store,
        methods=evaluation_methods,
        subset=subset_obj,
        settings=eval_settings,
        workers=settings["eval_workers"],
    )
    for method, state in evaluation.states.items():
        print(f"[state] {method}: {state.state}. {state.why}")
    results = evaluation.results
    results.to_csv(output_dir / "results.csv", index=False)
    print(f"[evaluate] per-cell results -> {output_dir / 'results.csv'}")

    try:
        leaderboard = evaluation.leaderboard()
    except ValueError as exc:
        print(f"[leaderboard] no leaderboard: {exc}")
        print("[leaderboard] write a second method or config for an Elo leaderboard.")
        return
    leaderboard.to_csv(output_dir / "leaderboard.csv")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    columns = [
        c
        for c in [
            "elo",
            "elo+",
            "elo-",
            "improvability",
            "normalized-error",
            "imputed",
            "n_datasets",
            "time_to_deploy_s",
            "time_infer_s",
            "time_end_to_end_s",
        ]
        if c in leaderboard.columns
    ]
    print(f"\n=== {METHOD_NAME} leaderboard ===")
    print(leaderboard[columns].to_string())
    print(f"[leaderboard] -> {output_dir / 'leaderboard.csv'}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = leaderboard.sort_values("elo")
        figure, axis = plt.subplots(figsize=(8, 0.35 * len(rows) + 1.4))
        spread = [rows["elo-"].to_numpy(), rows["elo+"].to_numpy()] if {"elo-", "elo+"} <= set(rows.columns) else None
        positions = range(len(rows))
        axis.errorbar(rows["elo"], positions, xerr=spread, fmt="none", ecolor="#1f4e79", capsize=3)
        axis.scatter(rows["elo"], positions, color="#1f4e79", zorder=3)
        axis.set_yticks(list(positions), [str(name) for name in rows.index])
        axis.set_xlabel("Elo")
        axis.set_title(f"TabArena-v0.2 · {settings['release']}", fontsize=10)
        axis.grid(axis="x", alpha=0.3)
        figure.tight_layout()
        figure.savefig(output_dir / "leaderboard.png", dpi=150)
        plt.close(figure)
        print(f"[leaderboard] figure -> {output_dir / 'leaderboard.png'}")
    except Exception as exc:  # plotting is optional
        print(f"[leaderboard] figure skipped: {type(exc).__name__}: {exc}")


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
    return {
        "release": args.release or RELEASE,
        "release_store": args.release_store if args.release_store is not None else RELEASE_STORE,
        "subset": args.subset or SUBSET,
        "datasets": datasets,
        "study": args.study if args.study is not None else STUDY,
        "configs": args.configs or CONFIGS_PER_METHOD,
        "official_results_hub": args.official_results_hub
        if args.official_results_hub is not None
        else OFFICIAL_RESULTS_HUB,
        "pull_official_results": not args.no_pull_official and PULL_OFFICIAL_RESULTS,
        "tabldm_src": tabldm_src,
        "cls_ckpt": args.cls_ckpt if args.cls_ckpt else str(CLS_CKPT_PATH),
        "reg_ckpt": args.reg_ckpt if args.reg_ckpt else str(REG_CKPT_PATH),
        "certificate_dir": Path(args.certificate_dir) if args.certificate_dir else CERTIFICATE_DIR,
        "certify_tier": args.certify_tier or CERTIFY_TIER,
        "certify_fit_budget_s": args.certify_fit_budget_s
        if args.certify_fit_budget_s is not None
        else CERTIFY_FIT_BUDGET_S,
        "uncertified_reason": args.uncertified_reason if args.uncertified_reason is not None else UNCERTIFIED_REASON,
        "reference_entry": args.reference_entry if args.reference_entry is not None else REFERENCE_ENTRY,
        "max_imputed_share": args.max_imputed_share if args.max_imputed_share is not None else MAX_IMPUTED_SHARE,
        "max_failed_share_of_dataset": args.max_failed_share_of_dataset
        if args.max_failed_share_of_dataset is not None
        else MAX_FAILED_SHARE_OF_DATASET,
        "save_root": Path(args.save_root) if args.save_root else SAVE_ROOT,
        "save_name": args.save_name if args.save_name is not None else SAVE_NAME,
        "bucket_root": Path(args.bucket_root) if args.bucket_root else BUCKET_ROOT,
        "workers": args.workers or WORKERS,
        "gpus_per_worker": args.gpus if args.gpus is not None else GPUS_PER_WORKER,
        "cpus_per_worker": args.cpus_per_worker or CPUS_PER_WORKER,
        "memory_gb": args.memory_gb or MEMORY_GB,
        "worker_hours": args.worker_hours or WORKER_HOURS,
        "eval_workers": args.eval_workers or EVAL_WORKERS,
        "env": _parse_pairs(args.env),
        "params": params,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "certify", "plan", "prepare", "run", "evaluate"],
        help="stage to run (default: all = certify? -> plan -> prepare -> run -> evaluate)",
    )
    parser.add_argument("--release", default=None)
    parser.add_argument("--release-store", default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--datasets", default=None, metavar="A,B")
    parser.add_argument("--study", default=None, help="study name; empty string for the arena leaderboard")
    parser.add_argument("--configs", type=int, default=None)
    parser.add_argument("--official-results-hub", default=None, help="HF storage bucket of official v0.2 results")
    parser.add_argument("--no-pull-official", action="store_true", help="do not pull official results into the bucket")
    parser.add_argument("--tabldm-src", default=None, help="directory containing the tabldm package")
    parser.add_argument("--cls-ckpt", default=None, help="classification checkpoint")
    parser.add_argument("--reg-ckpt", default=None, help="regression checkpoint")
    parser.add_argument("--certificate-dir", default=None)
    parser.add_argument("--certify-tier", default=None, choices=["fast", "contamination"])
    parser.add_argument("--certify-fit-budget-s", type=float, default=None)
    parser.add_argument(
        "--uncertified-reason", default=None, help="reason to plan without a certificate; '' requires one"
    )
    parser.add_argument(
        "--reference-entry", default=None, help="leaderboard reference entry, e.g. 'RandomForest (default)'"
    )
    parser.add_argument("--max-imputed-share", type=float, default=None)
    parser.add_argument("--max-failed-share-of-dataset", type=float, default=None)
    parser.add_argument("--save-root", default=None)
    parser.add_argument("--save-name", default=None)
    parser.add_argument("--bucket-root", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--cpus-per-worker", type=int, default=None)
    parser.add_argument("--memory-gb", type=int, default=None)
    parser.add_argument("--worker-hours", type=float, default=None)
    parser.add_argument("--eval-workers", type=int, default=None)
    parser.add_argument("--env", action="append", default=None, metavar="KEY=VALUE", help="set an env var for this run")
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
    parser.add_argument("--no-certify", action="store_true", help="only for stage=all: skip certify")
    args = parser.parse_args()

    settings = _settings_from_args(args)
    for key, value in settings["env"].items():
        os.environ[str(key)] = str(value)
    global TABLDM_ROOT, CLS_CKPT_PATH, REG_CKPT_PATH
    TABLDM_ROOT = Path(settings["tabldm_src"]).expanduser()
    CLS_CKPT_PATH = Path(settings["cls_ckpt"]).expanduser()
    REG_CKPT_PATH = Path(settings["reg_ckpt"]).expanduser()
    if str(TABLDM_ROOT) not in sys.path:
        sys.path.insert(0, str(TABLDM_ROOT))
    pythonpath = os.environ.get("PYTHONPATH", "")
    entries = [p for p in pythonpath.split(os.pathsep) if p]
    if str(TABLDM_ROOT) not in entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(TABLDM_ROOT), *entries])
    # Propagate effective values to worker/item subprocesses.
    os.environ["TABLDM_LOCAL_PARAMS"] = json.dumps(settings["params"], sort_keys=True)
    os.environ["TABLDM_LOCAL_SRC"] = str(TABLDM_ROOT)
    os.environ["TABLDM_LOCAL_CLS_CKPT"] = str(CLS_CKPT_PATH)
    os.environ["TABLDM_LOCAL_REG_CKPT"] = str(REG_CKPT_PATH)
    if settings["release_store"]:
        os.environ["DATA_FOUNDRY_RELEASE_STORE"] = str(settings["release_store"])
    register_tabldm_local(settings["params"])

    output_dir = Path(settings["save_root"]) / _run_name(settings)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[env]    python           : {sys.executable}")
    print(f"[release] {settings['release']} (store={settings['release_store'] or 'default'})")
    print(f"[eval]   method           : {METHOD_NAME}; official roster: {len(_official_methods())} methods")
    print(f"[eval]   subset           : {settings['subset']}; study={settings['study'] or 'leaderboard'}")
    print(f"[model]  source           : {TABLDM_ROOT}")
    print(f"[ckpt]   classification   : {CLS_CKPT_PATH}")
    print(f"[ckpt]   regression       : {REG_CKPT_PATH}")
    print(f"[params] estimator        : {settings['params'] if settings['params'] else '{} (estimator defaults)'}")
    print(f"[save]   output           : {output_dir}")

    stage = args.stage
    if stage in ("all", "certify") and not args.no_certify:
        try:
            _stage_certify(settings, output_dir)
        except Exception as exc:
            if settings["uncertified_reason"]:
                print(f"[certify] skipped/failed: {type(exc).__name__}: {exc}")
                print(f"[certify] planning with uncertified reason: {settings['uncertified_reason']}")
            else:
                raise
    if stage in ("all", "plan"):
        _stage_plan(settings, output_dir)
    if stage in ("all", "prepare"):
        _stage_prepare(settings, output_dir)
    if stage in ("all", "run"):
        _stage_run(settings, output_dir)
    if stage in ("all", "evaluate"):
        _stage_evaluate(settings, output_dir)


if __name__ == "__main__":
    main()
