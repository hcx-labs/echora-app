from datetime import UTC, datetime
from unittest.mock import Mock

from fastapi.testclient import TestClient

import backend.api.v1.auth.logout as logout
import backend.api.v1.auth.oidc_start as oidc_start
from core.config import reset_config_cache


def test_me_returns_only_public_fields(client, user):
    assert client.get("/api/v1/auth/me").json() == {
        "username": user["username"],
        "email": user["email"],
        "display_name": user["display_name"],
        "is_admin": False,
        "onboarding_complete": True,
        "navidrome_connection_id": None,
    }


def test_me_needs_a_session(anonymous):
    assert anonymous.get("/api/v1/auth/me").status_code == 401


def test_logout_deletes_the_session_and_clears_the_cookie(anonymous, monkeypatch):
    deleted = Mock()
    monkeypatch.setattr(logout, "delete_session", deleted)
    anonymous.cookies.set("echora_session", "token")
    response = anonymous.post("/api/v1/auth/logout")
    assert response.status_code == 204
    deleted.assert_called_once_with("token")
    cookie = response.headers["set-cookie"]
    assert cookie.startswith('echora_session=""') and "Path=/" in cookie


def test_logout_without_a_session(anonymous, monkeypatch):
    deleted = Mock()
    monkeypatch.setattr(logout, "delete_session", deleted)
    assert anonymous.post("/api/v1/auth/logout").status_code == 204
    deleted.assert_not_called()


def test_oidc_unconfigured(anonymous):
    assert anonymous.get("/api/v1/auth/oidc/status").json() == {
        "configured": False,
        "provider": "OIDC",
    }
    assert anonymous.get("/api/v1/auth/oidc/start").status_code == 503
    assert anonymous.get("/api/v1/auth/oidc/callback").status_code == 503


def test_callback_route_keeps_its_name(app):
    assert app.url_path_for("oidc_callback") == "/api/v1/auth/oidc/callback"


def test_dev_login_signs_in_without_the_provider_on_localhost(app, monkeypatch):
    monkeypatch.setenv("ECHORA_OIDC_DEV_LOGIN_EMAIL", "me@example.com")
    reset_config_cache()
    signed_in = Mock(return_value=("token", datetime(2030, 1, 1, tzinfo=UTC)))
    monkeypatch.setattr(oidc_start, "dev_sign_in", signed_in)
    with TestClient(app, base_url="http://localhost:3000") as local:
        assert local.get("/api/v1/auth/oidc/status").json()["configured"] is True
        response = local.get("/api/v1/auth/oidc/start", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "http://localhost:3000/home"
    assert response.headers["set-cookie"].startswith("echora_session=token")
    signed_in.assert_called_once_with("me@example.com")


def test_dev_login_refuses_a_deployment_even_with_a_forged_host(app, monkeypatch):
    monkeypatch.setenv("ECHORA_OIDC_DEV_LOGIN_EMAIL", "me@example.com")
    monkeypatch.setenv("ECHORA_OIDC_POST_LOGIN_REDIRECT", "https://echora.example.com/home")
    reset_config_cache()
    signed_in = Mock()
    monkeypatch.setattr(oidc_start, "dev_sign_in", signed_in)
    with TestClient(app, base_url="http://localhost:3000") as forged:
        assert forged.get("/api/v1/auth/oidc/start").status_code == 403
    signed_in.assert_not_called()


def test_dev_login_refuses_other_hosts(app, monkeypatch):
    monkeypatch.setenv("ECHORA_OIDC_DEV_LOGIN_EMAIL", "me@example.com")
    reset_config_cache()
    signed_in = Mock()
    monkeypatch.setattr(oidc_start, "dev_sign_in", signed_in)
    with TestClient(app, base_url="https://echora.example.com") as remote:
        assert remote.get("/api/v1/auth/oidc/start").status_code == 403
    signed_in.assert_not_called()
