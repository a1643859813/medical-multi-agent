from app import __main__ as app_main


def test_module_entrypoint_uses_host_and_port_environment(monkeypatch):
    calls = []
    monkeypatch.setenv("APP_HOST", "127.0.0.2")
    monkeypatch.setenv("APP_PORT", "8091")
    monkeypatch.setattr(app_main.uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    app_main.main()

    assert calls == [(("app.main:app",), {"host": "127.0.0.2", "port": 8091})]
