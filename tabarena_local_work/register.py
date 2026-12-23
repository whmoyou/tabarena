"""Register ``tabldm_local`` as an external TabArena method for v0.2 workers.

Set ``TABARENA_METHOD_MODULES=tabarena_local_work.register`` so that every tabflow worker
and item subprocess imports this module and knows the method.
"""

from __future__ import annotations

from tabarena.method import MethodEntry, register_method
from tabarena_local_work.run_tabldm_local_v02 import DEFAULT_CONFIG, METHOD_NAME, TabLDMLocalModel


def register() -> None:
    register_method(MethodEntry(name=METHOD_NAME, cls=TabLDMLocalModel, configs=(DEFAULT_CONFIG,)), replace=True)


register()
