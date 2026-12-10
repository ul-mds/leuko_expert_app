"""Console progress reporting: arm / repeat / fold / round, percent done and ETA."""

import logging
import time

logger = logging.getLogger("leukoexpert.progress")


def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Progress:
    """Tracks completed (arm, repeat, fold) units across the whole run."""

    def __init__(self, total_units: int, round_log_every: int = 5):
        self.total = total_units
        self.done = 0
        self.round_log_every = round_log_every
        self.start = time.time()

    def begin_unit(self, arm: str, repeat: int, n_repeats: int, fold: int,
                   n_folds: int) -> None:
        """Log the start of one fold run with overall percentage and ETA."""
        elapsed = time.time() - self.start
        eta = _fmt(elapsed / self.done * (self.total - self.done)) if self.done else "?"
        logger.info("[%d/%d | %3.0f%%] arm=%s | repeat %d/%d | fold %d/%d | "
                    "elapsed %s | ETA %s", self.done + 1, self.total,
                    100 * self.done / self.total, arm, repeat, n_repeats, fold,
                    n_folds, _fmt(elapsed), eta)

    def end_unit(self) -> None:
        self.done += 1

    def stage(self, message: str) -> None:
        """Log a stage message inside a fold (e.g. 'Stage A: Leipzig training')."""
        logger.info("    %s", message)

    def round(self, t: int, total: int, message: str) -> None:
        """Log a communication round (first, last and every ``round_log_every``)."""
        if t == 1 or t == total or t % self.round_log_every == 0:
            logger.info("    round %d/%d | %s", t, total, message)
