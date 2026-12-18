import logging
import math
import threading
import time
from dataclasses import dataclass, field
logger = logging.getLogger(__name__)
DEFAULT_MAX_STEPS = 15
DEFAULT_MAX_RUNTIME_SECONDS = 120
DEFAULT_MAX_TOOL_CALLS = 20
DEFAULT_MAX_RUN_COST_USD = 0.10
@dataclass
class ExecutionLimits:
    max_steps: int = DEFAULT_MAX_STEPS
    max_runtime_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_cost_usd: float = DEFAULT_MAX_RUN_COST_USD
    started_at: float | None = None
    steps_used: int = 0
    tool_calls_used: int = 0
    estimated_cost_usd: float = 0.0
    stopped_reason: str | None = None
    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False
    )
    def __post_init__(self):
        for name in (
            "max_steps",
            "max_runtime_seconds",
            "max_tool_calls"
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )
        if (
            isinstance(self.max_cost_usd, bool)
            or not isinstance(self.max_cost_usd, (int, float))
            or not math.isfinite(self.max_cost_usd)
            or self.max_cost_usd <= 0
        ):
            raise ValueError(
                "max_cost_usd must be a finite positive number."
            )
        if self.started_at is None:
            self.started_at = time.monotonic()
        elif (
            isinstance(self.started_at, bool)
            or not isinstance(self.started_at, (int, float))
            or not math.isfinite(self.started_at)
            or self.started_at < 0
        ):
            raise ValueError(
                "started_at must be a valid monotonic timestamp."
            )
        if (
            isinstance(self.steps_used, bool)
            or not isinstance(self.steps_used, int)
            or self.steps_used < 0
        ):
            raise ValueError("steps_used must be a non-negative integer.")
        if (
            isinstance(self.tool_calls_used, bool)
            or not isinstance(self.tool_calls_used, int)
            or self.tool_calls_used < 0
        ):
            raise ValueError(
                "tool_calls_used must be a non-negative integer."
            )
        if (
            isinstance(self.estimated_cost_usd, bool)
            or not isinstance(self.estimated_cost_usd, (int, float))
            or not math.isfinite(self.estimated_cost_usd)
            or self.estimated_cost_usd < 0
        ):
            raise ValueError(
                "estimated_cost_usd must be finite and non-negative."
            )
        self.estimated_cost_usd = float(self.estimated_cost_usd)
    @property
    def elapsed_seconds(self):
        return max(
            0.0,
            time.monotonic() - self.started_at
        )
    def _check_limits_locked(self):
        if self.stopped_reason:
            return {
                "allowed": False,
                "reason": self.stopped_reason
            }
        if self.elapsed_seconds >= self.max_runtime_seconds:
            self.stopped_reason = "Maximum execution time reached"
        elif self.steps_used > self.max_steps:
            self.stopped_reason = "Maximum agent steps reached"
        elif self.tool_calls_used > self.max_tool_calls:
            self.stopped_reason = "Maximum tool calls reached"
        elif self.estimated_cost_usd > self.max_cost_usd:
            self.stopped_reason = "Maximum execution cost reached"
        if self.stopped_reason:
            logger.warning(
                "Agent execution stopped: %s",
                self.stopped_reason
            )
            return {
                "allowed": False,
                "reason": self.stopped_reason
            }
        return {
            "allowed": True,
            "reason": None
        }
    def check_limits(self):
        with self._lock:
            return self._check_limits_locked()
    def record_step(self):
        with self._lock:
            status = self._check_limits_locked()
            if not status["allowed"]:
                return status
            if self.steps_used >= self.max_steps:
                self.stopped_reason = "Maximum agent steps reached"
                return {
                    "allowed": False,
                    "reason": self.stopped_reason
                }
            self.steps_used += 1
            return {
                "allowed": True,
                "reason": None
            }
    def record_tool_call(self):
        with self._lock:
            status = self._check_limits_locked()
            if not status["allowed"]:
                return status
            if self.tool_calls_used >= self.max_tool_calls:
                self.stopped_reason = "Maximum tool calls reached"
                return {
                    "allowed": False,
                    "reason": self.stopped_reason
                }
            self.tool_calls_used += 1
            return {
                "allowed": True,
                "reason": None
            }
    def record_cost(self, cost_usd):
        if (
            isinstance(cost_usd, bool)
            or not isinstance(cost_usd, (int, float))
            or not math.isfinite(cost_usd)
            or cost_usd < 0
        ):
            raise ValueError(
                "cost_usd must be a finite non-negative number."
            )
        with self._lock:
            status = self._check_limits_locked()
            if not status["allowed"]:
                return status
            new_cost = self.estimated_cost_usd + float(cost_usd)
            if new_cost > self.max_cost_usd:
                self.stopped_reason = "Maximum execution cost reached"
                return {
                    "allowed": False,
                    "reason": self.stopped_reason
                }
            self.estimated_cost_usd = new_cost
            return {
                "allowed": True,
                "reason": None
            }
    def get_summary(self):
        with self._lock:
            status = self._check_limits_locked()
            return {
                "steps_used": self.steps_used,
                "max_steps": self.max_steps,
                "tool_calls_used": self.tool_calls_used,
                "max_tool_calls": self.max_tool_calls,
                "elapsed_seconds": round(
                    self.elapsed_seconds,
                    2
                ),
                "max_runtime_seconds": self.max_runtime_seconds,
                "estimated_cost_usd": round(
                    self.estimated_cost_usd,
                    8
                ),
                "max_cost_usd": self.max_cost_usd,
                "allowed": status["allowed"],
                "stopped_reason": self.stopped_reason
            }
def create_execution_limits(
    max_steps=DEFAULT_MAX_STEPS,
    max_runtime_seconds=DEFAULT_MAX_RUNTIME_SECONDS,
    max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
    max_cost_usd=DEFAULT_MAX_RUN_COST_USD
):
    return ExecutionLimits(
        max_steps=max_steps,
        max_runtime_seconds=max_runtime_seconds,
        max_tool_calls=max_tool_calls,
        max_cost_usd=max_cost_usd
    )
