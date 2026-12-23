# tabarena_local_work

Local evaluation framework for the `tabldm_local` model on TabArena.

## TabArena-v0.1 flow (local caches under shared-tools)

`run_tabldm_local_v01.py` runs the TabArena-v0.1 flow against the local caches:

1. `plan` (optional; resolve scope and check checkpoints/experiments)
2. `run` through `TabArenaContext` + `TabArenaV0pt1ExperimentBundle`
3. `evaluate` loads the cached results and scores against the complete TabArena-v0.1 baseline leaderboard

Data and baseline caches point at `shared-tools`:

- `OPENML_CACHE` = `/mnt/ai-car-miks/wanghong17/shared-tools/.openml-cache` (`TA_OPENML_CACHE`)
- `TABARENA_CACHE` = `/mnt/ai-car-miks/wanghong17/shared-tools/tabarena-cache` (`TABARENA_CACHE`)

Changeable settings are in the config block at the top of `run_tabldm_local_v01.py` and can be
passed on the command line or through `run_tabldm_local_v01.sh`:

- `--openml-cache`, `--tabarena-cache`, `--subset`, `--datasets`, `--protocol`
- `--tabldm-src`, `--cls-ckpt`, `--reg-ckpt`
- `--params-json '{"enhance": false}'` or repeatable `--param KEY=VALUE`, `--random-state`
- `--score-subsets`, `--save-root`, `--save-name`, `--shard I/N`
- `--num-gpus`, `--num-cpus`, `--time-limit-s`, `--env KEY=VALUE`

```bash
bash tabarena_local_work/run_tabldm_local_v01.sh plan --subset lite
bash tabarena_local_work/run_tabldm_local_v01.sh all --subset lite --datasets diabetes --num-gpus 0
bash tabarena_local_work/run_tabldm_local_v01.sh run --subset full --protocol official --shard 0/4
bash tabarena_local_work/run_tabldm_local_v01.sh evaluate --subset full --protocol official
```

Outputs under `<SAVE_ROOT>/<SAVE_NAME>/` (`outputs_v01/` by default):

- `experiments/`: cached fit results (`results.pkl` per task/split)
- `eval/subsets/<subset>/`: leaderboard CSVs and figures
- `leaderboard_<subset>.csv`: the full leaderboard (every method the context scored, sorted by Elo),
  `leaderboard_<subset>_ours.csv`: the `tabldm_local` row(s) only, `summary.csv`: a cross-subset summary

The leaderboard always compares against every official TabArena-v0.1 baseline loaded by
`TabArenaContext`; no baseline subset is configurable.

## TabArena-v0.2 flow (complete path, leaderboard output)

`run_tabldm_local_v02.py` runs the TabArena-v0.2 flow end to end:

1. `certify` (optional; can be skipped with `UNCERTIFIED_REASON`)
2. `plan` through `TabArenaV0pt2Context`
3. `prepare` the run mirror
4. `run` locally through `tabflow` (one process per item, fallback/retry handled)
5. `evaluate`: pack, upload into a local results bucket, evaluate and write a leaderboard

All changeable settings are in the single config block at the top of `run_tabldm_local_v02.py`
and can also be passed on the command line:

- `--release`, `--release-store`, `--subset`, `--datasets`, `--study`, `--configs`
- `--official-results-hub`, `--no-pull-official`
- `--tabldm-src`, `--cls-ckpt`, `--reg-ckpt`
- `--params-json '{"random_state": 0}'` or repeatable `--param KEY=VALUE`
- `--certificate-dir`, `--certify-tier`, `--certify-fit-budget-s`,
  `--uncertified-reason`, `--no-certify`
- `--reference-entry`, `--max-imputed-share`, `--max-failed-share-of-dataset`
- `--save-root`, `--save-name`, `--bucket-root`
- `--workers`, `--gpus`, `--cpus-per-worker`, `--memory-gb`, `--worker-hours`,
  `--eval-workers`, `--env KEY=VALUE`

Python usage from the repository root:

```bash
python -P tabarena_local_work/run_tabldm_local_v02.py all
python -P tabarena_local_work/run_tabldm_local_v02.py plan --subset lite --gpus 1
python -P tabarena_local_work/run_tabldm_local_v02.py run --gpus 1
python -P tabarena_local_work/run_tabldm_local_v02.py evaluate
python -P tabarena_local_work/run_tabldm_local_v02.py certify
python -P tabarena_local_work/run_tabldm_local_v02.py all --no-certify \
    --save-name my_run --params-json '{"enhance": false}'
```

Shell wrapper `run_tabldm_local_v02.sh` (executable) exposes the same options through top-level
variables or command-line arguments:

```bash
bash tabarena_local_work/run_tabldm_local_v02.sh
bash tabarena_local_work/run_tabldm_local_v02.sh plan --gpus 1 --subset lite
GPUS=2 SAVE_NAME=my_run bash tabarena_local_work/run_tabldm_local_v02.sh all
bash tabarena_local_work/run_tabldm_local_v02.sh all \
    --save-name my_run --params-json '{"enhance": false}'
```

Outputs under `<SAVE_ROOT>/<SAVE_NAME>/`:

- `run/`: the run store (planned batch + item records/arrays)
- `mirror/`: the prepared task/feature mirror
- `packs/`: per-method packed uploads
- `bucket/`: local results bucket (uploads + reference files)
- `results.csv`: per-cell evaluation results
- `leaderboard.csv`, `leaderboard.png`: leaderboard with Elo/rank/improvability

The script plans and runs `tabldm_local` only. At evaluation time it reads the complete
TabArena-v0.2 leaderboard roster (the 22 methods of `TabArenaV0pt2Alpha` / the arena ledger) from the
official results bucket and adds `tabldm_local` to that full field, so the Elo leaderboard always
compares against every official method rather than a hand-picked subset. The method is registered
externally through `TABARENA_METHOD_MODULES=tabarena_local_work.register` (`register.py`), so no
existing TabArena file is edited.
