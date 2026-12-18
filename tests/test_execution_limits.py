
import pytest

from src.agent.execution_limits import ExecutionLimits


def test_execution_limits_initial_state():
    limits = ExecutionLimits(
        max_steps=15,
        max_runtime_seconds=120,
        max_tool_calls=20,
        max_cost_usd=0.10
    )

    assert limits.steps_used == 0
    assert limits.tool_calls_used == 0
    assert limits.estimated_cost_usd == 0.0
    assert limits.stopped_reason is None

    result = limits.check_limits()

    assert result["allowed"] is True
    assert result["reason"] is None


def test_execution_step_limit():
    limits = ExecutionLimits(max_steps=2)

    assert limits.record_step()["allowed"] is True
    assert limits.record_step()["allowed"] is True

    result = limits.record_step()

    assert result["allowed"] is False
    assert result["reason"] == "Maximum agent steps reached"


def test_tool_call_limit():
    limits = ExecutionLimits(max_tool_calls=2)

    assert limits.record_tool_call()["allowed"] is True
    assert limits.record_tool_call()["allowed"] is True

    result = limits.record_tool_call()

    assert result["allowed"] is False
    assert result["reason"] == "Maximum tool calls reached"


def test_cost_limit():
    limits = ExecutionLimits(max_cost_usd=0.05)

    assert limits.record_cost(0.03)["allowed"] is True
    assert limits.record_cost(0.02)["allowed"] is True

    result = limits.record_cost(0.01)

    assert result["allowed"] is False
    assert result["reason"] == "Maximum execution cost reached"


def test_runtime_limit(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "src.agent.execution_limits.time.monotonic",
        lambda: current_time[0]
    )

    limits = ExecutionLimits(max_runtime_seconds=10)

    current_time[0] = 111.0

    result = limits.check_limits()

    assert result["allowed"] is False
    assert result["reason"] == "Maximum execution time reached"


def test_record_usage_summary():
    limits = ExecutionLimits(
        max_steps=10,
        max_tool_calls=5,
        max_runtime_seconds=120,
        max_cost_usd=0.10
    )

    limits.record_step()
    limits.record_step()
    limits.record_tool_call()
    limits.record_cost(0.025)

    summary = limits.get_summary()

    assert summary["steps_used"] == 2
    assert summary["max_steps"] == 10
    assert summary["tool_calls_used"] == 1
    assert summary["max_tool_calls"] == 5
    assert summary["estimated_cost_usd"] == 0.025
    assert summary["max_cost_usd"] == 0.10
    assert summary["max_runtime_seconds"] == 120
    assert summary["stopped_reason"] is None


def test_invalid_execution_limits():
    with pytest.raises(ValueError):
        ExecutionLimits(max_steps=0)

    with pytest.raises(ValueError):
        ExecutionLimits(max_runtime_seconds=0)

    with pytest.raises(ValueError):
        ExecutionLimits(max_tool_calls=0)

    with pytest.raises(ValueError):
        ExecutionLimits(max_cost_usd=0)


def test_negative_cost_rejected():
    limits = ExecutionLimits()

    with pytest.raises(ValueError):
        limits.record_cost(-0.01)


def test_stopped_limit_cannot_be_reopened():
    limits = ExecutionLimits(max_steps=1)

    assert limits.record_step()["allowed"] is True

    result = limits.record_step()

    assert result["allowed"] is False
    assert result["reason"] == "Maximum agent steps reached"

    repeated_result = limits.check_limits()

    assert repeated_result["allowed"] is False
    assert repeated_result["reason"] == "Maximum agent steps reached"
