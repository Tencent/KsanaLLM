# Copyright 2026 Tencent Inc. All rights reserved.
"""Request-scoped proxy for downloading images."""

import os
import urllib.request
from urllib.error import HTTPError
from urllib.parse import urlsplit

try:
    from utilize.logger import get_logger
    logger = get_logger("utilize.image_proxy")
except ImportError:  # package layout without the top-level `utilize` alias
    import logging
    logger = logging.getLogger("utilize.image_proxy")


def _redact_proxy(proxy: str) -> str:
    """Strip userinfo so proxy credentials never reach the logs."""
    parts = urlsplit(proxy)
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal; urlsplit drops the brackets
        host = f"[{host}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:  # non-numeric port; the open() call will report it
        port = ""
    return f"{parts.scheme}://{host}{port}"


class _ProxyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not forward proxy credentials to the redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme not in ("http", "https"):
            raise HTTPError(newurl, code, "Unsupported image redirect scheme", headers, fp)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Proxy-authorization")
        return redirected


def image_proxy_urlopen(url, *, timeout, default_open=urllib.request.urlopen):
    """Use KSANA_IMAGE_PROXY only for this image request when configured."""
    proxy = os.environ.get("KSANA_IMAGE_PROXY", "").strip()
    if not proxy:
        logger.debug("image download (direct): %s", url)
        return default_open(url, timeout=timeout)
    if urlsplit(proxy).scheme != "http" or not urlsplit(proxy).hostname:
        raise ValueError("KSANA_IMAGE_PROXY must be an HTTP proxy URL")
    safe_proxy = _redact_proxy(proxy)
    logger.debug("image download via proxy %s: %s", safe_proxy, url)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy}), _ProxyRedirectHandler()
    )
    try:
        return opener.open(url, timeout=timeout)
    except Exception as exc:
        logger.debug("image download failed via proxy %s: %s: %s", safe_proxy, url, exc)
        raise
