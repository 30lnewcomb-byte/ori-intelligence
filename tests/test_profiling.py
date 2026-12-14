from tensorflow_core.profiling import MODEL_PROFILE, PROFILE_LOCK, model_profile_snapshot, record_model_profile


def test_model_profile_aggregates_latency_tokens_and_errors():
    with PROFILE_LOCK:
        MODEL_PROFILE.clear()

    record_model_profile("ori-small", 100.0, output_tokens=20, success=True)
    record_model_profile("ori-small", 300.0, output_tokens=30, success=False)

    profile = model_profile_snapshot()["ori-small"]
    assert profile["requests"] == 2
    assert profile["errors"] == 1
    assert profile["average_latency_ms"] == 200.0
    assert profile["max_latency_ms"] == 300.0
    assert profile["output_tokens"] == 50
    assert profile["average_output_tokens_per_second"] == 125.0

