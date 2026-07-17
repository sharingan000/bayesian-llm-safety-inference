from scripts.run_gate04_api_pilot import normalized_finish_reason


def test_normalized_finish_reason_maps_provider_length_values() -> None:
    assert normalized_finish_reason("MAX_TOKENS") == "length"
    assert normalized_finish_reason("length") == "length"
    assert normalized_finish_reason("STOP") == "stop"
    assert normalized_finish_reason(None) is None
