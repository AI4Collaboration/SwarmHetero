"""Minimal AlgoTune Task base class and task registry shim.

Vendored tasks from oripress/AlgoTune (MIT/Apache license; see ALGOTUNE_LICENSE)
import `Task` and `register_task` from `AlgoTuneTasks.base`.
"""

from __future__ import annotations

from typing import Any

TASK_REGISTRY: dict[str, type[Task]] = {}


def register_task(name: str):
    def decorator(cls: type[Task]) -> type[Task]:
        TASK_REGISTRY[name] = cls
        cls.task_name = name
        return cls

    return decorator


class Task:
    task_name: str = ""

    def __init__(self, **kwargs: Any):
        self.task_name = getattr(self.__class__, "task_name", self.__class__.__name__)

    def generate_problem(self, n: int, random_seed: int = 1) -> Any:
        raise NotImplementedError

    def solve(self, problem: Any) -> Any:
        raise NotImplementedError

    def is_solution(self, problem: Any, solution: Any) -> bool:
        raise NotImplementedError
