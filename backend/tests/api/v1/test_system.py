def test_health(anonymous):
    assert anonymous.get("/api/v1/system/health").json() == {
        "status": "ok",
        "service": "echora-backend",
    }


def test_capabilities(anonymous):
    models = anonymous.get("/api/v1/system/capabilities").json()["models"]
    assert models["muq_mulan"] == {"status": "available", "audio": True, "text": True}


def test_health_answers_on_the_event_loop():
    """Probes must pass while every worker thread is busy, so health never uses one."""
    import inspect

    from backend.api.v1.system.health import Health

    assert inspect.iscoroutinefunction(Health.handle)
