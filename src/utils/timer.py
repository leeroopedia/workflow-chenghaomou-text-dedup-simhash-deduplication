"""Pipeline timing utility for tracking step durations."""

import logging
import time
from types import TracebackType
from typing import Any

logger = logging.getLogger(__name__)


class TimerContext:
    """Context manager for timing a named pipeline step."""

    def __init__(self, timer: "Timer", name: str) -> None:
        self.timer = timer
        self.name = name
        self.start_time: float | None = None

    def __enter__(self) -> None:
        self.start_time = time.perf_counter()
        logger.info(f"Starting: {self.name}")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_value is not None:
            raise exc_value
        if self.start_time is None:
            raise RuntimeError(f"Timer '{self.name}' was not started")
        elapsed = time.perf_counter() - self.start_time
        self.timer.elapsed_times[self.name] = elapsed
        logger.info(f"Completed: {self.name} ({elapsed:.2f}s)")


class Timer:
    """Pipeline timer that tracks elapsed time for each named step.

    Examples
    --------
    >>> timer = Timer()
    >>> with timer("Step 1"):
    ...     pass  # do work
    >>> "Step 1" in timer.elapsed_times
    True
    """

    def __init__(self) -> None:
        self.elapsed_times: dict[str, float] = {}

    def __call__(self, name: str) -> TimerContext:
        return TimerContext(self, name)

    def report(self, additional_info: dict[str, Any] | None = None) -> None:
        """Log a summary of all timed steps.

        Parameters
        ----------
        additional_info : dict[str, Any] | None
            Additional key-value pairs to include in the report.
        """
        total_time = sum(
            v for k, v in self.elapsed_times.items() if k.lower() != "total"
        )
        pad = max((len(name) for name in self.elapsed_times), default=0) + 2

        for name, elapsed in self.elapsed_times.items():
            if name.lower() == "total":
                logger.info(f"{name:>{pad}}: {elapsed:.2f}s")
            else:
                pct = (elapsed / total_time * 100) if total_time > 0 else 0
                logger.info(f"{name:>{pad}}: {elapsed:.2f}s ({pct:.1f}%)")

        if additional_info:
            for key, value in additional_info.items():
                logger.info(f"{key:>{pad}}: {value}")
