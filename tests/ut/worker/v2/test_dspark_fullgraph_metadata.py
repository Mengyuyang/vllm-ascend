from types import SimpleNamespace

from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
    AscendDSparkSpeculator,
)


def test_update_draft_attn_metadata_uses_padded_query_count():
    speculator = object.__new__(AscendDSparkSpeculator)
    speculator.num_query_per_req = 5
    metadata = {
        "layer.0": SimpleNamespace(actual_seq_lengths_q=[5, 10]),
        "layer.1": SimpleNamespace(actual_seq_lengths_q=[5, 10]),
    }

    result = speculator._update_draft_attn_metadata(
        metadata,
        num_reqs_padded=39,
    )

    expected = list(range(5, 196, 5))
    assert result is metadata
    assert metadata["layer.0"].actual_seq_lengths_q == expected
    assert metadata["layer.1"].actual_seq_lengths_q == expected
    assert metadata["layer.0"].actual_seq_lengths_q[-1] == 195
