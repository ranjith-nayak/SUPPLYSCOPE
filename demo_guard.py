"""Small safety layer for running SUPPLYSCOPE as a public demo.

It keeps the shared Gemini quota from being used up by one visitor, reuses
answers to repeated opening questions, and turns errors into plain messages.
Limits are kept in memory, so they start again when the app restarts.
"""

import os
import threading
from datetime import datetime, timezone

MAX_QUESTION_CHARS = 400
MAX_CACHED_ANSWERS = 100


def _limit(name, default):
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


class DemoGuard:
    """Count questions for the whole app and remember opening answers."""

    def __init__(self):
        self.session_limit = _limit("DEMO_SESSION_LIMIT", 10)
        self.daily_limit = _limit("DEMO_DAILY_LIMIT", 150)
        self._lock = threading.Lock()
        self._day = None
        self._used_today = 0
        self._answers = {}

    def check(self, question, session_used):
        """Return a message if the question can't be answered, else None."""
        if len(question) > MAX_QUESTION_CHARS:
            return f"Please keep questions under {MAX_QUESTION_CHARS} characters."
        if session_used >= self.session_limit:
            return (
                f"You've used all {self.session_limit} demo questions for this visit. "
                "Investigation Mode and Root Cause Analysis still work without a limit."
            )
        with self._lock:
            today = datetime.now(timezone.utc).date()
            if today != self._day:
                self._day, self._used_today = today, 0
            if self._used_today >= self.daily_limit:
                return (
                    "The demo has reached its question limit for today. Please try again "
                    "tomorrow. Investigation Mode and Root Cause Analysis still work."
                )
            self._used_today += 1
        return None

    def cached(self, kind, question):
        with self._lock:
            return self._answers.get((kind, question.strip().lower()))

    def remember(self, kind, question, response):
        with self._lock:
            if len(self._answers) < MAX_CACHED_ANSWERS:
                self._answers[(kind, question.strip().lower())] = response


def debug_enabled():
    """Technical details are shown only when SUPPLYSCOPE_DEBUG=1."""
    return os.getenv("SUPPLYSCOPE_DEBUG", "") == "1"


def friendly_error(exc):
    text = f"{type(exc).__name__} {exc}".lower()
    if any(word in text for word in ("429", "quota", "resource_exhausted", "rate limit")):
        return "The AI service is busy right now. Please wait a minute and try again."
    if any(word in text for word in ("api_key", "api key", "401", "403", "permission_denied")):
        return "The AI service isn't set up correctly, so this question can't be answered right now."
    return "I couldn't complete that analysis. Try asking it in a different way."
