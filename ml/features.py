"""Ball-by-ball feature engineering from match state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ml.constants import FEATURE_COLUMNS


def overs_to_balls(overs: float) -> int:
    """Convert cricket overs notation (e.g. 15.3) to total legal balls."""
    whole = int(overs)
    balls_in_partial = round((overs - whole) * 10)
    if balls_in_partial >= 6:
        whole += balls_in_partial // 6
        balls_in_partial = balls_in_partial % 6
    return whole * 6 + balls_in_partial


def balls_to_overs(balls: int) -> float:
    return balls // 6 + (balls % 6) / 10.0


def compute_run_rate(runs: int, balls: int) -> float:
    if balls <= 0:
        return 0.0
    return runs / balls * 6.0


def compute_required_run_rate(runs_needed: int, balls_remaining: int) -> float:
    if balls_remaining <= 0:
        return 99.0 if runs_needed > 0 else 0.0
    return runs_needed / balls_remaining * 6.0


@dataclass
class MatchState:
    format: str  # "T20" or "ODI"
    innings_number: int  # 1 or 2
    max_overs: int
    balls_bowled: int
    wickets_lost: int
    current_score: int
    target: int | None  # runs to win (2nd innings only)
    venue_par_score: float
    batting_elo: float
    bowling_elo: float

    @property
    def max_balls(self) -> int:
        return self.max_overs * 6

    @property
    def balls_remaining(self) -> int:
        return max(0, self.max_balls - self.balls_bowled)

    @property
    def wickets_remaining(self) -> int:
        return max(0, 10 - self.wickets_lost)

    @property
    def current_run_rate(self) -> float:
        return compute_run_rate(self.current_score, self.balls_bowled)

    @property
    def runs_needed(self) -> float:
        if self.target is None:
            return float("nan")
        return max(0, self.target - self.current_score)

    @property
    def required_run_rate(self) -> float:
        if self.target is None:
            return float("nan")
        return compute_required_run_rate(int(self.runs_needed), self.balls_remaining)

    @property
    def rrr_minus_crr(self) -> float:
        if self.target is None:
            return float("nan")
        return self.required_run_rate - self.current_run_rate

    @property
    def score_vs_par(self) -> float:
        if self.balls_bowled <= 0:
            return 0.0
        projected = self.current_score / self.balls_bowled * self.max_balls
        return projected - self.venue_par_score

    def to_features(self) -> dict[str, float]:
        return {
            "balls_remaining": float(self.balls_remaining),
            "wickets_remaining": float(self.wickets_remaining),
            "current_score": float(self.current_score),
            "current_run_rate": self.current_run_rate,
            "target": float(self.target) if self.target is not None else 0.0,
            "required_run_rate": (
                self.required_run_rate if self.target is not None else 0.0
            ),
            "runs_needed": self.runs_needed if self.target is not None else 0.0,
            "rrr_minus_crr": (
                self.rrr_minus_crr if self.target is not None else 0.0
            ),
            "venue_par_score": self.venue_par_score,
            "batting_elo": self.batting_elo,
            "bowling_elo": self.bowling_elo,
            "score_vs_par": self.score_vs_par,
            "innings_number": float(self.innings_number),
        }

    def to_vector(self) -> list[float]:
        return [self.to_features()[col] for col in FEATURE_COLUMNS]


def state_from_live_score(
    *,
    match_type: str,
    innings_number: int,
    max_overs: int,
    runs: int,
    wickets: int,
    overs: float,
    target: int | None,
    venue_par_score: float = 150.0,
    batting_elo: float = 1500.0,
    bowling_elo: float = 1500.0,
) -> MatchState:
    """Build MatchState from CricketData.org live score fields."""
    fmt = match_type.upper()
    if fmt == "T20":
        max_overs = max_overs or 20
    elif fmt in ("ODI", "ODM"):
        fmt = "ODI"
        max_overs = max_overs or 50
    else:
        max_overs = max_overs or 20

    return MatchState(
        format=fmt,
        innings_number=innings_number,
        max_overs=max_overs,
        balls_bowled=overs_to_balls(overs),
        wickets_lost=wickets,
        current_score=runs,
        target=target if innings_number == 2 else None,
        venue_par_score=venue_par_score,
        batting_elo=batting_elo,
        bowling_elo=bowling_elo,
    )


def model_key_for_state(state: MatchState) -> str:
    if state.format not in ("T20", "ODI"):
        return "unsupported"
    fmt = "t20" if state.format == "T20" else "odi"
    inn = "innings1" if state.innings_number == 1 else "innings2"
    return f"{fmt}_{inn}"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default
