"""Shared core types and complexity-class metadata for P vs. NP case studies."""

from .types import (
    Assignment,
    Clause,
    CNF,
    ComplexityClass,
    CaseStudySpec,
    SolveResult,
    CASE_STUDY_REGISTRY,
)

__all__ = [
    "Assignment",
    "Clause",
    "CNF",
    "ComplexityClass",
    "CaseStudySpec",
    "SolveResult",
    "CASE_STUDY_REGISTRY",
]
