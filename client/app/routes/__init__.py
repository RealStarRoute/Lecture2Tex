# -*- coding: utf-8 -*-
"""WebUI REST API 领域路由分发器。"""
from __future__ import annotations

from app.routes import cloud_routes, jobs_routes, pku_routes, system_routes, tools_routes, vault_routes

DOMAIN_ROUTERS = (
    system_routes.dispatch,
    cloud_routes.dispatch,
    pku_routes.dispatch,
    tools_routes.dispatch,
    vault_routes.dispatch,
    jobs_routes.dispatch,
)


def dispatch_api(srv, handler, method: str, path: str, q: dict, cfg: dict,
                 username: str, local_client: bool) -> bool:
    """按领域路由表依次匹配 `/api/*` 请求；命中返回 True，否则 False。"""
    for route_fn in DOMAIN_ROUTERS:
        if route_fn(srv, handler, method, path, q, cfg, username, local_client):
            return True
    return False
