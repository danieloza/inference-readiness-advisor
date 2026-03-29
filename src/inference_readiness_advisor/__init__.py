"""Inference readiness advisor package."""

from .advisor import build_report
from .profiling import profile_machine

__all__ = ["build_report", "profile_machine"]
