#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from typing import Any, cast

import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
    DSparkSpeculator,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.spec_decode.utils import DynamicSpecScheduler
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_wrapper


class AscendDSparkSpeculator(DSparkSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self.input_batch: InputBatch | None = None

        dynamic_spec_config = get_ascend_config().dynamic_spec_config
        self.dynamic_spec: DynamicSpecScheduler | None = None
        self._confidence_logits: torch.Tensor | None = None
        if dynamic_spec_config.method == "dspark":
            if vllm_config.scheduler_config.async_scheduling:
                raise ValueError(
                    "MRV2 DSpark learned-confidence scheduling requires "
                    "async_scheduling=False. The asynchronous scheduler does not "
                    "consume per-request draft lengths."
                )
            assert vllm_config.speculative_config is not None
            if vllm_config.speculative_config.draft_sample_method != "greedy":
                raise ValueError(
                    "MRV2 DSpark learned-confidence scheduling currently requires "
                    "draft_sample_method='greedy'."
                )
            if getattr(self, "_draft_topk", None) is not None:
                raise ValueError(
                    "MRV2 DSpark learned-confidence scheduling does not yet "
                    "support dspark_draft_topk. The training target is aligned "
                    "with the dense greedy proposal distribution."
                )

            self.dynamic_spec = DynamicSpecScheduler(
                method="dspark",
                method_params=dynamic_spec_config.method_params,
                max_batch_size=self.max_num_reqs,
                num_speculative_tokens=self.num_speculative_steps,
                device=device,
            )
            # Persistent graph output. FULL graph always drafts the configured
            # maximum K; only the prefix length sent to the target verifier is
            # selected dynamically outside the graph.
            self._confidence_logits = torch.empty(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.float32,
                device=device,
            )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        if self.dynamic_spec is not None:
            if (
                not hasattr(model, "confidence_logits")
                or not getattr(model, "enable_confidence_head", False)
            ):
                raise RuntimeError(
                    "MRV2 DSpark learned-confidence scheduling was enabled, "
                    "but the draft checkpoint did not load an enabled "
                    "confidence head."
                )
            confidence_target_mode = str(
                getattr(
                    getattr(model, "config", None),
                    "confidence_target_mode",
                    "",
                )
                or ""
            ).strip().lower()
            if confidence_target_mode != "greedy_proposal_probability":
                raise RuntimeError(
                    "MRV2 DSpark learned-confidence scheduling uses dense "
                    "greedy proposals, so the draft checkpoint must declare "
                    "confidence_target_mode='greedy_proposal_probability'; "
                    f"got {confidence_target_mode!r}. Train and save the "
                    "confidence head under fixed-K MRV2 before enabling the "
                    "dynamic scheduler; relabeling old overlap weights is not "
                    "a valid conversion."
                )
        return model

    def _write_confidence_logits(
        self,
        sample_hidden: torch.Tensor,
        markov_embeds: list[torch.Tensor],
    ) -> None:
        assert self._confidence_logits is not None
        num_reqs, num_steps, hidden_size = sample_hidden.shape
        flat_hidden = sample_hidden.reshape(num_reqs * num_steps, hidden_size)
        flat_markov = torch.stack(markov_embeds, dim=1).reshape(
            num_reqs * num_steps,
            -1,
        )
        confidence = self.model.confidence_logits(
            flat_hidden,
            flat_markov.to(flat_hidden.dtype),
        )
        self._confidence_logits[:num_reqs].copy_(
            confidence.reshape(num_reqs, num_steps)
        )

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self.dynamic_spec is None:
            # Keep the native fixed-K path byte-for-byte at runtime when dynamic
            # scheduling is disabled, including probabilistic/top-k variants.
            super()._sample_sequential(num_reqs, head_hidden)
            return

        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]].view(
            num_reqs,
            n_spec,
            -1,
        )
        base_logits = self.model.compute_draft_logits(
            sample_hidden.view(num_sample, -1)
        ).view(num_reqs, n_spec, -1)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        confidence_markov_embeds: list[torch.Tensor] = []

        for step in range(n_spec):
            # Reuse this exact predecessor embedding for both the Markov
            # proposal bias and its aligned acceptance-confidence estimate.
            markov_embed = self.model.markov_embed(prev)
            confidence_markov_embeds.append(markov_embed)
            logits = base_logits[:, step] + self.model.markov_bias(markov_embed)
            sampled = self.model.map_draft_to_target(logits.argmax(dim=-1))
            self.draft_tokens[:num_reqs, step] = sampled
            prev = sampled
        # One batched confidence projection is substantially cheaper than K
        # tiny linear calls and remains inside the fixed-K FULL graph.
        self._write_confidence_logits(
            sample_hidden,
            confidence_markov_embeds,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        # The Ascend graph manager is patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # It needs this speculator to update full-graph params, so set it here.
        self.query_cudagraph_manager.speculator = self
        self.query_cudagraph_manager.update_stream = self.update_stream

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        self._context_slot_mappings = self._context_slot_mappings.to(torch.int32)  # type: ignore[has-type]
        # npu needs attn_backends to update full graph params in run_fullgraph.
        attn_backends: dict[str, type[AttentionBackend]] = {}
        active_layer_names = self.draft_attn_layer_names
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            layer_names = kv_cache_group_spec.layer_names
            if active_layer_names is not None:
                layer_names = list(active_layer_names.intersection(layer_names))

            layer_type = cast(type[Any], AttentionLayerBase)
            attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)

            for layer_name in layer_names:
                attn_backends[layer_name] = attn_layers[layer_name].get_attn_backend()

        self.attn_backends = attn_backends

    # The signature is split on vllm_version_is: v0.26.0's
    # _build_draft_attn_metadata does not accept seq_lens_cpu_upper_bound /
    # step; d02df748bf+ does.
    if vllm_version_is("0.26.0"):

        def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
            num_tokens_padded = num_reqs_padded * self.num_query_per_req
            assert self.input_batch is not None
            with build_attn_metadata_wrapper():
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=self.input_batch.num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    causal=self._group_causal,
                )
            return [attn_metadata]
    else:

        def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
            num_tokens_padded = num_reqs_padded * self.num_query_per_req
            assert self.input_batch is not None
            with build_attn_metadata_wrapper():
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=self.input_batch.num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=self.num_query_per_req,
                    causal=self._group_causal,
                )
            return [attn_metadata]

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp: torch.Tensor | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        self.input_batch = input_batch
        with build_attn_metadata_wrapper():
            draft_tokens = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                num_tokens_across_dp,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile=is_profile,
            )
        if self.dynamic_spec is not None and not dummy_run and not is_profile:
            assert self._confidence_logits is not None
            self.dynamic_spec.update_from_confidence_logits(
                self._confidence_logits[: input_batch.num_reqs]
            )
        return draft_tokens
