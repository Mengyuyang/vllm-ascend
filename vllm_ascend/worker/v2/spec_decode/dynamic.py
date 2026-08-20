# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Synchronous MRV2 transport for per-request speculative lengths."""

from collections.abc import Callable

import torch
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.async_utils import async_copy_to_np
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


class DynamicDraftTokensHandler:
    """Add per-request K to the existing draft-token D2H transaction.

    The wrapped vLLM handler already owns the copy stream/event used for
    structured-output draft tokens. Reusing both means the CPU waits once for
    the complete payload: full draft ids when needed, and dynamic prefix
    lengths unconditionally.
    """

    def __init__(
        self,
        draft_tokens_handler: DraftTokensHandler,
        get_num_verify_tokens: Callable[[], torch.Tensor | None],
    ) -> None:
        self._draft_tokens_handler = draft_tokens_handler
        self._get_num_verify_tokens = get_num_verify_tokens
        self._num_verify_tokens_np = None

    def set_draft_tokens(
        self,
        input_batch: InputBatch,
        draft_tokens: torch.Tensor,
    ) -> None:
        if self._num_verify_tokens_np is not None:
            raise RuntimeError(
                "The previous DSpark dynamic draft batch was not consumed before "
                "the next batch was produced."
            )

        handler = self._draft_tokens_handler
        handler.set_draft_tokens(input_batch, draft_tokens)

        num_reqs = len(handler.req_ids)
        num_verify_tokens = self._get_num_verify_tokens()
        if num_verify_tokens is None:
            raise RuntimeError(
                "DSpark dynamic verification lengths were not produced before "
                "draft-token transport."
            )
        if num_verify_tokens.ndim != 1 or num_verify_tokens.shape[0] < num_reqs:
            raise RuntimeError(
                "DSpark dynamic verification lengths must be a one-dimensional "
                "tensor covering every active request."
            )

        current_stream = torch.cuda.current_stream(handler.device)
        handler.copy_stream.wait_stream(current_stream)
        with torch.cuda.stream(handler.copy_stream):
            self._num_verify_tokens_np = async_copy_to_np(
                num_verify_tokens[:num_reqs]
            )
            # Record the same event after both copies. For non-structured
            # batches this is the only D2H payload; for structured batches it
            # follows the full draft-token copy enqueued by the wrapped handler.
            handler.copy_event.record()

    def get_draft_tokens(self) -> DraftTokenIds:
        handler = self._draft_tokens_handler
        if self._num_verify_tokens_np is None:
            raise RuntimeError(
                "DSpark dynamic verification lengths are unavailable for the "
                "current draft batch."
            )

        handler.copy_event.synchronize()
        if handler.draft_tokens_np is not None:
            draft_token_ids = handler.draft_tokens_np.tolist()
        else:
            draft_token_ids = None

        verify_lengths = self._num_verify_tokens_np.tolist()
        if len(verify_lengths) != len(handler.req_ids) or (
            draft_token_ids is not None
            and len(draft_token_ids) != len(handler.req_ids)
        ):
            raise RuntimeError(
                "DSpark dynamic verification-length count does not match the "
                "draft-token request count."
            )

        trimmed_draft_token_ids: list[list[int]] = []
        for req_index, (req_id, verify_length) in enumerate(
            zip(
                handler.req_ids,
                verify_lengths,
                strict=True,
            )
        ):
            verify_length = int(verify_length)
            if not 0 <= verify_length <= handler.num_draft_tokens:
                raise RuntimeError(
                    f"Invalid DSpark verification length {verify_length} for "
                    f"request {req_id!r}; expected a value in "
                    f"[0, {handler.num_draft_tokens}]."
                )
            if draft_token_ids is None:
                trimmed_draft_token_ids.append([-1] * verify_length)
            else:
                trimmed_draft_token_ids.append(
                    draft_token_ids[req_index][:verify_length]
                )

        output = DraftTokenIds(handler.req_ids, trimmed_draft_token_ids)
        # Synchronous EngineCore consumes exactly one draft payload per model
        # step. Clear the pending marker so repeated take() calls cannot reuse
        # a stale request/K pairing.
        self._num_verify_tokens_np = None
        return output
