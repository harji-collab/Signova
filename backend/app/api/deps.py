from __future__ import annotations

from fastapi import Request

from ..services.container import Services


def services(request: Request) -> Services:
    return request.app.state.services
