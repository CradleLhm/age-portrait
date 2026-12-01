"""Public entry point for age-portrait inference."""

from .inference import TARGET_AGES, PortraitError, PortraitGenerator, generate_ages

__all__ = ["TARGET_AGES", "PortraitError", "PortraitGenerator", "generate_ages"]
