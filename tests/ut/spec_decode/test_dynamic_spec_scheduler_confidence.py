# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for graph-produced DSpark confidence scheduling."""

import pytest
import torch

from vllm_ascend.spec_decode.utils import DynamicSpecScheduler


def test_update_from_confidence_logits_allocates_prefix_budget() -> None:
    scheduler = DynamicSpecScheduler(
        method="dspark",
        method_params={
            "initial_verify_budget_per_req": 2,
            "budget_update_interval": 100,
            "min_verify_tokens": 1,
        },
        max_batch_size=4,
        num_speculative_tokens=3,
        device=torch.device("cpu"),
    )
    conditional_probs = torch.tensor(
        [
            [0.9, 0.9, 0.1],
            [0.8, 0.7, 0.6],
        ],
        dtype=torch.float32,
    )

    keep_lengths = scheduler.update_from_confidence_logits(
        torch.logit(conditional_probs)
    )

    # With a shared budget of two tokens per request, the two best candidate
    # survival positions are position 1 in each request.
    assert keep_lengths.tolist() == [2, 2]


def test_update_from_confidence_logits_recomputes_shared_budget() -> None:
    scheduler = DynamicSpecScheduler(
        method="dspark",
        method_params={
            "initial_verify_budget_per_req": 3,
            "budget_update_interval": 1,
            "budget_threshold": 0.8,
            "min_verify_tokens": 1,
        },
        max_batch_size=2,
        num_speculative_tokens=3,
        device=torch.device("cpu"),
    )

    keep_lengths = scheduler.update_from_confidence_logits(
        torch.logit(torch.full((2, 3), 0.5))
    )

    assert scheduler.budget_k == 1
    assert keep_lengths.tolist() == [1, 1]


def test_lower_threshold_selects_a_larger_shared_budget() -> None:
    def updated_budget(threshold: float) -> int:
        scheduler = DynamicSpecScheduler(
            method="dspark",
            method_params={
                "initial_verify_budget_per_req": 3,
                "budget_update_interval": 1,
                "budget_threshold": threshold,
                "min_verify_tokens": 1,
            },
            max_batch_size=1,
            num_speculative_tokens=3,
            device=torch.device("cpu"),
        )
        scheduler.update_from_confidence_logits(
            torch.logit(torch.full((1, 3), 0.9))
        )
        return scheduler.budget_k

    assert updated_budget(0.70) == 3
    assert updated_budget(0.85) == 1


def test_update_from_confidence_logits_rejects_non_dspark_scheduler() -> None:
    scheduler = DynamicSpecScheduler(
        method="dflash",
        method_params={},
        max_batch_size=2,
        num_speculative_tokens=3,
        device=torch.device("cpu"),
    )

    with pytest.raises(ValueError, match="only supported for DSpark"):
        scheduler.update_from_confidence_logits(torch.zeros((1, 3)))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_confidence_falls_back_to_fixed_max_k(bad_value: float) -> None:
    scheduler = DynamicSpecScheduler(
        method="dspark",
        method_params={
            "initial_verify_budget_per_req": 1,
            "budget_update_interval": 100,
            "min_verify_tokens": 1,
        },
        max_batch_size=2,
        num_speculative_tokens=3,
        device=torch.device("cpu"),
    )
    confidence_logits = torch.zeros((2, 3), dtype=torch.float32)
    confidence_logits[0, 1] = bad_value

    keep_lengths = scheduler.update_from_confidence_logits(confidence_logits)

    assert keep_lengths.tolist() == [3, 3]


@pytest.mark.parametrize(
    ("method_params", "error"),
    [
        ({"budget_update_interval": 0}, "budget_update_interval must be positive"),
        ({"budget_threshold": float("nan")}, "budget_threshold must be finite"),
        ({"min_verify_tokens": 0}, "Verification budgets must satisfy"),
        (
            {"initial_verify_budget_per_req": 2, "min_verify_tokens": 3},
            "Verification budgets must satisfy",
        ),
        (
            {"initial_verify_budget_per_req": 4},
            "Verification budgets must satisfy",
        ),
    ],
)
def test_dynamic_scheduler_rejects_invalid_budget_contract(
    method_params: dict,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        DynamicSpecScheduler(
            method="dspark",
            method_params=method_params,
            max_batch_size=2,
            num_speculative_tokens=3,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("confidence_logits", "error"),
    [
        (torch.zeros(3), "must have shape"),
        (torch.zeros((3, 3)), "exceeds the configured maximum"),
        (torch.zeros((1, 2)), "does not match num_speculative_tokens"),
    ],
)
def test_update_from_confidence_logits_validates_shape(
    confidence_logits: torch.Tensor,
    error: str,
) -> None:
    scheduler = DynamicSpecScheduler(
        method="dspark",
        method_params={},
        max_batch_size=2,
        num_speculative_tokens=3,
        device=torch.device("cpu"),
    )

    with pytest.raises(ValueError, match=error):
        scheduler.update_from_confidence_logits(confidence_logits)
