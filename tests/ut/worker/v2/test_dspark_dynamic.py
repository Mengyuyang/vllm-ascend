# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contract tests for MRV2 DSpark learned-confidence scheduling."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_ascend.worker.v2.spec_decode import dynamic as dynamic_transport
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as dspark_module
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
    AscendDSparkSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dynamic import DynamicDraftTokensHandler


class _FakeDSparkModel:
    def __init__(self) -> None:
        self.markov_inputs: list[torch.Tensor] = []
        self.confidence_calls = 0

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((hidden_states.shape[0], 4), dtype=torch.float32)
        logits[torch.arange(hidden_states.shape[0]), torch.tensor([1, 2, 3])] = 1
        return logits

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.markov_inputs.append(token_ids.clone())
        return token_ids.to(torch.float32).unsqueeze(-1)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return torch.zeros((markov_embed.shape[0], 4), dtype=torch.float32)

    def apply_markov_bias_gathered(
        self,
        markov_embed: torch.Tensor,
        logits: torch.Tensor,
        base_values: torch.Tensor,
        draft_indices: torch.Tensor,
    ) -> torch.Tensor:
        return logits.scatter_(1, draft_indices, base_values)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def confidence_logits(
        self,
        hidden_states: torch.Tensor,
        markov_embeds: torch.Tensor,
    ) -> torch.Tensor:
        self.confidence_calls += 1
        return hidden_states[:, 0] + markov_embeds[:, 0]


def test_dspark_confidence_reuses_aligned_markov_embedding() -> None:
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.dynamic_spec = object()
    speculator.num_speculative_steps = 3
    speculator.sample_indices = torch.tensor([0, 1, 2])
    speculator.input_buffers = SimpleNamespace(input_ids=torch.tensor([4]))
    speculator._anchor_idx = torch.tensor([0])
    speculator.draft_tokens = torch.zeros((1, 3), dtype=torch.int64)
    speculator._confidence_logits = torch.zeros((1, 3), dtype=torch.float32)
    speculator._draft_topk = None
    speculator.model = _FakeDSparkModel()

    speculator._sample_sequential(
        num_reqs=1,
        head_hidden=torch.tensor([[10.0], [20.0], [30.0]]),
    )

    assert speculator.draft_tokens.tolist() == [[1, 2, 3]]
    assert speculator._confidence_logits.tolist() == [[14.0, 21.0, 32.0]]
    assert [tokens.tolist() for tokens in speculator.model.markov_inputs] == [
        [4],
        [1],
        [2],
    ]
    assert speculator.model.confidence_calls == 1


def test_dspark_dynamic_disabled_delegates_to_native_path(monkeypatch) -> None:
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.dynamic_spec = None
    head_hidden = torch.tensor([[1.0]])
    called = []

    def native_sample(self, num_reqs, received_hidden):
        called.append((self, num_reqs, received_hidden))

    monkeypatch.setattr(DSparkSpeculator, "_sample_sequential", native_sample)

    speculator._sample_sequential(1, head_hidden)

    assert called == [(speculator, 1, head_hidden)]


def test_dspark_dynamic_rejects_async_scheduling(monkeypatch) -> None:
    def initialize_native(self, vllm_config, device) -> None:
        self.max_num_reqs = 4
        self.num_speculative_steps = 3

    monkeypatch.setattr(DSparkSpeculator, "__init__", initialize_native)
    monkeypatch.setattr(
        dspark_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            dynamic_spec_config=SimpleNamespace(method="dspark", method_params={})
        ),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=SimpleNamespace(draft_sample_method="greedy"),
    )

    with pytest.raises(ValueError, match="requires async_scheduling=False"):
        AscendDSparkSpeculator(vllm_config, torch.device("cpu"))


def test_dspark_dynamic_rejects_reduced_draft_topk(monkeypatch) -> None:
    def initialize_native(self, vllm_config, device) -> None:
        self.max_num_reqs = 4
        self.num_speculative_steps = 3
        self._draft_topk = 2

    monkeypatch.setattr(DSparkSpeculator, "__init__", initialize_native)
    monkeypatch.setattr(
        dspark_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            dynamic_spec_config=SimpleNamespace(method="dspark", method_params={})
        ),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=SimpleNamespace(draft_sample_method="greedy"),
    )

    with pytest.raises(ValueError, match="does not yet support dspark_draft_topk"):
        AscendDSparkSpeculator(vllm_config, torch.device("cpu"))


def test_dspark_dynamic_disabled_does_not_restrict_async(monkeypatch) -> None:
    def initialize_native(self, vllm_config, device) -> None:
        self.max_num_reqs = 4
        self.num_speculative_steps = 3

    monkeypatch.setattr(DSparkSpeculator, "__init__", initialize_native)
    monkeypatch.setattr(
        dspark_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            dynamic_spec_config=SimpleNamespace(method=None, method_params={})
        ),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=SimpleNamespace(draft_sample_method="probabilistic"),
    )

    speculator = AscendDSparkSpeculator(vllm_config, torch.device("cpu"))

    assert speculator.dynamic_spec is None
    assert speculator._confidence_logits is None


def test_dspark_dynamic_requires_loaded_confidence_head(monkeypatch) -> None:
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.dynamic_spec = object()
    monkeypatch.setattr(
        DSparkSpeculator,
        "load_draft_model",
        lambda self, target_model, target_attn_layer_names: SimpleNamespace(
            enable_confidence_head=False
        ),
    )

    with pytest.raises(RuntimeError, match="did not load an enabled confidence head"):
        speculator.load_draft_model(object(), set())


@pytest.mark.parametrize(
    "confidence_target_mode",
    [None, "rejection_sampling_overlap"],
)
def test_dspark_dynamic_rejects_misaligned_confidence_target(
    monkeypatch,
    confidence_target_mode,
) -> None:
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.dynamic_spec = object()
    loaded_model = SimpleNamespace(
        enable_confidence_head=True,
        confidence_logits=lambda *_args: None,
        config=SimpleNamespace(confidence_target_mode=confidence_target_mode),
    )
    monkeypatch.setattr(
        DSparkSpeculator,
        "load_draft_model",
        lambda self, target_model, target_attn_layer_names: loaded_model,
    )

    with pytest.raises(
        RuntimeError,
        match="confidence_target_mode='greedy_proposal_probability'",
    ):
        speculator.load_draft_model(object(), set())


def test_dspark_dynamic_accepts_greedy_aligned_confidence_target(monkeypatch) -> None:
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.dynamic_spec = object()
    loaded_model = SimpleNamespace(
        enable_confidence_head=True,
        confidence_logits=lambda *_args: None,
        config=SimpleNamespace(
            confidence_target_mode="greedy_proposal_probability"
        ),
    )
    monkeypatch.setattr(
        DSparkSpeculator,
        "load_draft_model",
        lambda self, target_model, target_attn_layer_names: loaded_model,
    )

    assert speculator.load_draft_model(object(), set()) is loaded_model


class _FakeEvent:
    def __init__(self) -> None:
        self.records = 0
        self.synchronizations = 0

    def record(self) -> None:
        self.records += 1

    def synchronize(self) -> None:
        self.synchronizations += 1


class _FakeStream:
    def __init__(self) -> None:
        self.waited_for = None

    def wait_stream(self, stream) -> None:
        self.waited_for = stream


class _FakeDraftTokensHandler:
    def __init__(self, *, structured: bool) -> None:
        self.device = torch.device("cpu")
        self.copy_stream = _FakeStream()
        self.copy_event = _FakeEvent()
        self.structured = structured
        self.req_ids: list[str] = []
        self.num_draft_tokens = 0
        self.draft_tokens_np = None

    def set_draft_tokens(self, input_batch, draft_tokens) -> None:
        self.req_ids = input_batch.req_ids
        self.num_draft_tokens = draft_tokens.shape[1]
        if self.structured:
            self.draft_tokens_np = draft_tokens.numpy()
            # Mirror vLLM's first event record after its structured-output copy.
            self.copy_event.record()
        else:
            self.draft_tokens_np = None


@pytest.mark.parametrize("structured", [False, True])
def test_dynamic_draft_transport_trims_with_one_completion_event(
    monkeypatch,
    structured: bool,
) -> None:
    handler = _FakeDraftTokensHandler(structured=structured)
    verify_lengths = torch.tensor([1, 3], dtype=torch.int32)
    dynamic_handler = DynamicDraftTokensHandler(  # type: ignore[arg-type]
        handler,
        lambda: verify_lengths,
    )
    current_stream = object()
    monkeypatch.setattr(
        dynamic_transport.torch.cuda,
        "current_stream",
        lambda device: current_stream,
    )
    monkeypatch.setattr(
        dynamic_transport.torch.cuda,
        "stream",
        lambda stream: nullcontext(),
    )
    monkeypatch.setattr(
        dynamic_transport,
        "async_copy_to_np",
        lambda tensor: tensor.numpy(),
    )

    dynamic_handler.set_draft_tokens(
        SimpleNamespace(req_ids=["request-0", "request-1"]),
        torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64),
    )
    output = dynamic_handler.get_draft_tokens()

    expected = [[10], [20, 21, 22]] if structured else [[-1], [-1, -1, -1]]
    assert output.req_ids == ["request-0", "request-1"]
    assert output.draft_token_ids == expected
    assert handler.copy_stream.waited_for is current_stream
    assert handler.copy_event.synchronizations == 1
    # Structured output records once after draft ids and again after K. The
    # latter record is the sole completion boundary consumed by the CPU.
    assert handler.copy_event.records == (2 if structured else 1)

    with pytest.raises(RuntimeError, match="unavailable for the current draft batch"):
        dynamic_handler.get_draft_tokens()


def test_dynamic_draft_transport_rejects_invalid_k() -> None:
    handler = _FakeDraftTokensHandler(structured=False)
    handler.req_ids = ["request-0"]
    handler.num_draft_tokens = 3
    dynamic_handler = DynamicDraftTokensHandler(  # type: ignore[arg-type]
        handler,
        lambda: None,
    )
    dynamic_handler._num_verify_tokens_np = np.array([4], dtype=np.int32)

    with pytest.raises(RuntimeError, match="Invalid DSpark verification length"):
        dynamic_handler.get_draft_tokens()


def test_dynamic_draft_transport_rejects_unconsumed_batch_overwrite() -> None:
    handler = _FakeDraftTokensHandler(structured=False)
    dynamic_handler = DynamicDraftTokensHandler(  # type: ignore[arg-type]
        handler,
        lambda: torch.tensor([1], dtype=torch.int32),
    )
    dynamic_handler._num_verify_tokens_np = np.array([1], dtype=np.int32)

    with pytest.raises(RuntimeError, match="previous DSpark dynamic draft batch"):
        dynamic_handler.set_draft_tokens(
            SimpleNamespace(req_ids=["request-0"]),
            torch.tensor([[10, 11, 12]], dtype=torch.int64),
        )
