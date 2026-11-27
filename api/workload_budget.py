"""Explicit budgets for candidate extraction and source-bound review."""
from dataclasses import dataclass
import math


@dataclass
class ReadBudget:
    max_files: int
    max_bytes: int
    attempts: int = 0
    source_bytes: int = 0
    extracted_bytes: int = 0

    @property
    def exhausted(self):
        return (self.attempts >= self.max_files or self.source_bytes >= self.max_bytes
                or self.extracted_bytes >= self.max_bytes)

    def admit(self, source_size):
        if self.exhausted:
            return False
        # Even rejected candidates consume the bounded candidate examination budget.
        self.attempts += 1
        if source_size > self.max_bytes - self.source_bytes:
            return False
        self.source_bytes += source_size
        return True

    def accept_text(self, size):
        self.extracted_bytes += size  # Charge work even when the text is discarded.
        return self.extracted_bytes <= self.max_bytes


def review_reserve(statement_count, seconds_per_call=8):
    """Both contextual assessment and entailment audit, plus one repair packet."""
    packets = 2 * math.ceil(statement_count / 2) + 2
    return max(20, packets * seconds_per_call)
