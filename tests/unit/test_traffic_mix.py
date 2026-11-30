"""Paraphrased traffic: the same requests worded in other ways, for measuring non-repeating load."""

import pytest

from agent_jit.eval.supportdesk import classify, make_mixed_requests, make_requests


def test_every_paraphrase_is_understood_as_the_same_request_kind_and_values() -> None:
    plain = make_requests(6, seed=3)
    mixed = make_mixed_requests(6, seed=3, canonical_share=0.0)
    assert len(mixed) == len(plain)
    for before, after in zip(plain, mixed, strict=True):
        assert before.text != after.text
        assert classify(before.text) == classify(after.text)
        assert before.kind == after.kind


def test_full_canonical_share_is_the_original_workload() -> None:
    assert [r.text for r in make_mixed_requests(6, 3, 1.0)] == [r.text for r in make_requests(6, 3)]


def test_the_share_controls_how_many_requests_keep_the_canonical_wording() -> None:
    canonical = {r.text for r in make_requests(12, seed=3)}
    mixed = make_mixed_requests(12, seed=3, canonical_share=0.5)
    kept = sum(r.text in canonical for r in mixed)
    assert 0.3 < kept / len(mixed) < 0.7


def test_a_share_outside_zero_to_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="canonical_share"):
        make_mixed_requests(6, 3, 1.5)
