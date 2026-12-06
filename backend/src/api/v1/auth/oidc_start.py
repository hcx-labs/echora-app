"""``GET /auth/oidc/start``."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Response
from starlette.responses import RedirectResponse

from backend.api.endpoint import Endpoint
from backend.config import OidcConfig
from backend.sessions.oidc import LOOPBACK_HOSTS, dev_sign_in, oidc_client
from backend.sessions.store import set_session_cookie

logger = logging.getLogger(__name__)


class OidcStart(Endpoint):
    """Redirect to the provider's sign-in page (or sign in directly with the dev login)."""

    method = "GET"
    path = "/oidc/start"

    async def handle(self, request: Request) -> Response:
        config = OidcConfig.load()
        if config.dev_login_email:
            # The request's host can be forged; the configured post-login page cannot, and on a
            # deployment it is never on localhost.
            configured_host = urlsplit(config.post_login_redirect).hostname
            if request.url.hostname not in LOOPBACK_HOSTS or configured_host not in LOOPBACK_HOSTS:
                raise HTTPException(status_code=403, detail="Dev login only works on localhost")
            logger.warning("Dev login: signing in %s without the provider", config.dev_login_email)
            token, expires_at = dev_sign_in(config.dev_login_email)
            response = RedirectResponse(config.post_login_redirect, status_code=303)
            set_session_cookie(response, token, expires_at)
            return response
        client = oidc_client()
        if client is None:
            raise HTTPException(status_code=503, detail="OIDC is not configured")
        redirect_uri = config.redirect_uri or str(request.url_for("oidc_callback"))
        return await client.authorize_redirect(request, redirect_uri)
