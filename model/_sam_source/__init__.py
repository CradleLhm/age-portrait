"""Expose the pinned upstream checkout as a private package."""

from model.inference import WEIGHTS_DIR


__path__ = [str(WEIGHTS_DIR / "sam_runtime")]
