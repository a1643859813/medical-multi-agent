"""Explicit route-to-skill registry for the medical Agent."""

from __future__ import annotations

from .base import BaseSkill
from ..schemas import RouteType


class SkillRegistry:
    """Store explicitly registered skills; missing routes return ``None``."""

    _FORBIDDEN_ROUTES = {RouteType.NON_MEDICAL, RouteType.FALLBACK}

    def __init__(self) -> None:
        self._skills: dict[RouteType, BaseSkill] = {}

    def register(self, route: RouteType, skill: BaseSkill) -> None:
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
        if route in self._FORBIDDEN_ROUTES:
            raise ValueError(f"route {route.value} cannot be registered")
        self._validate_skill(skill)
        if route in self._skills:
            raise ValueError(f"route {route.value} is already registered")
        self._skills[route] = skill

    def get(self, route: RouteType) -> BaseSkill | None:
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
        return self._skills.get(route)

    def has(self, route: RouteType) -> bool:
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
        return route in self._skills

    def registered_routes(self) -> set[RouteType]:
        return set(self._skills)

    @staticmethod
    def _validate_skill(skill: object) -> None:
        name = getattr(skill, "name", None)
        run = getattr(skill, "run", None)
        if not isinstance(name, str) or not name.strip() or not callable(run):
            raise TypeError("skill must provide a non-empty name and callable run method")
