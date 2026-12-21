"""Plain-text dataset progress for terminals, Windows consoles and log files."""
import math
import time


def duration(seconds):
    if seconds is None:
        return "estimating..."
    seconds = math.ceil(max(0.0, seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class DatasetProgress:
    """Estimate remaining collection time from completed episodes."""

    def __init__(self, total_episodes, log_every=25, log_seconds=10.0, clock=None):
        if total_episodes < 1 or log_every < 1 or not math.isfinite(log_seconds) or log_seconds <= 0:
            raise ValueError("Episode totals, --log-every and --log-seconds must be positive and finite")
        self.clock = clock or time.monotonic
        self.total_episodes = total_episodes
        self.log_every = log_every
        self.log_seconds = log_seconds
        self.started = self.clock()
        self.completed = 0

    def start_split(self, name, episodes):
        self.name = name
        self.split_episodes = episodes
        self.split_completed = 0
        self.decisions = 0
        self.split_started = self.clock()
        self.report(self.split_started)

    def step(self):
        self.decisions += 1
        now = self.clock()
        if now - self.last_report >= self.log_seconds:
            self.report(now)

    def episode_done(self):
        self.split_completed += 1
        self.completed += 1
        now = self.clock()
        if (self.split_completed == 1 or self.split_completed == self.split_episodes
                or self.split_completed % self.log_every == 0
                or now - self.last_report >= self.log_seconds):
            self.report(now)

    def report(self, now):
        elapsed = now - self.started
        split_elapsed = now - self.split_started
        split_eta = (split_elapsed / self.split_completed
                     * (self.split_episodes - self.split_completed)) if self.split_completed else None
        total_eta = (elapsed / self.completed
                     * (self.total_episodes - self.completed)) if self.completed else None
        print(
            f"[{self.name}] episodes {self.split_completed:,}/{self.split_episodes:,} "
            f"({100 * self.split_completed / self.split_episodes:.1f}%) | "
            f"overall {self.completed:,}/{self.total_episodes:,} "
            f"({100 * self.completed / self.total_episodes:.1f}%) | "
            f"decisions {self.decisions:,} | elapsed {duration(elapsed)} | "
            f"split ETA {duration(split_eta)} | total ETA {duration(total_eta)}",
            flush=True,
        )
        self.last_report = now
