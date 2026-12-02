"""Medium loop: falsification-gated skill memory, SkillPlumber coverage, SIM meta-memory, & EvoDisco consolidation."""

from .distiller import (
    SkillDistiller,
    attribute_skill_coverage,
    distill_skills_from_dreams,
    extract_deviation_episodes,
    falsification_check,
)
from .meta import (
    MEMORY_OPERATORS,
    MetaExperience,
    MetaMemoryStore,
    compute_plasticity_metrics,
)
from .store import SkillEntry, SkillStore, format_skills_for_prompt

__all__ = [
    "MEMORY_OPERATORS",
    "MetaExperience",
    "MetaMemoryStore",
    "SkillDistiller",
    "SkillEntry",
    "SkillStore",
    "attribute_skill_coverage",
    "compute_plasticity_metrics",
    "distill_skills_from_dreams",
    "extract_deviation_episodes",
    "falsification_check",
    "format_skills_for_prompt",
]
