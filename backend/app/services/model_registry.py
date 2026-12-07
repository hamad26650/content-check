"""Thread-safe process-wide cache for trained inference modules."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

logger = logging.getLogger("authenticity.models")


class ModelUnavailable(RuntimeError):
    """Raised when a configured local model artifact cannot be loaded."""


class ModelRegistry:
    """Load each packaged predictor once and retain clear failure state."""

    def __init__(self, factories: dict[str, Callable[[], Any]] | None = None) -> None:
        self.factories = factories or {
            "scam": self._nlp_factory,
            "url": self._url_factory,
            "ai_image": self._image_factory,
        }
        self.instances: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.attempts: dict[str, int] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _nlp_factory() -> Any:
        from ml.nlp.predictor import ScamMessagePredictor

        return ScamMessagePredictor(explanation_samples=50)

    @staticmethod
    def _url_factory() -> Any:
        from ml.url.predictor import URLPredictor

        return URLPredictor()

    @staticmethod
    def _image_factory() -> Any:
        from ml.image.predictor import ImagePredictor

        return ImagePredictor()

    def load_all(self) -> None:
        """Attempt startup loading without stopping the API when one model is absent."""
        for name in self.factories:
            try:
                self.get(name)
            except ModelUnavailable:
                continue

    def get(self, name: str) -> Any:
        """Return a cached model or try one lazy load, reporting artifact errors."""
        if name not in self.factories:
            raise ModelUnavailable(f"Model '{name}' is not configured.")
        with self._lock:
            if name in self.instances:
                return self.instances[name]
            if self.attempts.get(name, 0) >= 2:
                message = self.errors.get(name, "Model loading failed.")
                raise ModelUnavailable(f"Model '{name}' is unavailable: {message}")
            try:
                self.attempts[name] = self.attempts.get(name, 0) + 1
                instance = self.factories[name]()
            except Exception as exc:
                message = str(exc)[:300] or type(exc).__name__
                self.errors[name] = message
                logger.warning("Model load failed for %s: %s", name, message)
                raise ModelUnavailable(
                    f"Model '{name}' is unavailable: {message}"
                ) from exc
            self.instances[name] = instance
            self.errors.pop(name, None)
            return instance

    def status(self) -> dict[str, dict[str, Any]]:
        """Return model availability and any load failure, without user data."""
        return {
            name: {
                "available": name in self.instances,
                "error": self.errors.get(name),
                "loaded_once": name in self.instances,
                "load_attempts": self.attempts.get(name, 0),
            }
            for name in self.factories
        }
