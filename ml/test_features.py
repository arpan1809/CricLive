"""Test match feature engineering — multi-day, up to 4 innings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ml.constants import TEST_FEATURE_COLUMNS
from ml.features import compute_run_rate


@dataclass
class TestMatchState:
    format: str = "TEST"
    innings_number: int = 1  # 1–4
    balls_bowled: int = 0
    wickets_lost: int = 0
    current_score: int = 0
    match_lead: int = 0  # batting team lead in match (+ ahead, - trail)
    opponent_total: int = 0  # opponent completed innings runs before this one
    target: int | None = None  # 4th innings chase only
    venue_par_first: float = 300.0
    venue_par_fourth: float = 250.0
    batting_elo: float = 1500.0
    bowling_elo: float = 1500.0

    @property
    def wickets_remaining(self) -> int:
        return max(0, 10 - self.wickets_lost)

    @property
    def current_run_rate(self) -> float:
        return compute_run_rate(self.current_score, self.balls_bowled)

    @property
    def runs_needed(self) -> float:
        if self.target is None or self.innings_number != 4:
            return 0.0
        return float(max(0, self.target - self.current_score))

    @property
    def runs_per_wicket_needed(self) -> float:
        if self.innings_number != 4 or self.runs_needed <= 0:
            return 0.0
        return self.runs_needed / max(1, self.wickets_remaining)

    def to_features(self) -> dict[str, float]:
        return {
            "innings_number": float(self.innings_number),
            "current_score": float(self.current_score),
            "wickets_remaining": float(self.wickets_remaining),
            "current_run_rate": self.current_run_rate,
            "match_lead": float(self.match_lead),
            "opponent_total": float(self.opponent_total),
            "target": float(self.target) if self.target is not None else 0.0,
            "runs_needed": self.runs_needed,
            "runs_per_wicket_needed": self.runs_per_wicket_needed,
            "venue_par_first": self.venue_par_first,
            "venue_par_fourth": self.venue_par_fourth,
            "batting_elo": self.batting_elo,
            "bowling_elo": self.bowling_elo,
            "balls_bowled_in_innings": float(self.balls_bowled),
        }

    def to_vector(self) -> list[float]:
        return [self.to_features()[col] for col in TEST_FEATURE_COLUMNS]


def model_key_for_test_state(state: TestMatchState) -> str:
    return f"test_innings{state.innings_number}"


def state_from_live_test(
    *,
    innings_number: int,
    runs: int,
    wickets: int,
    overs: float,
    match_lead: int,
    opponent_total: int,
    target: int | None,
    venue_par_first: float = 300.0,
    venue_par_fourth: float = 250.0,
    batting_elo: float = 1500.0,
    bowling_elo: float = 1500.0,
) -> TestMatchState:
    from ml.features import overs_to_balls

    return TestMatchState(
        innings_number=innings_number,
        balls_bowled=overs_to_balls(overs),
        wickets_lost=wickets,
        current_score=runs,
        match_lead=match_lead,
        opponent_total=opponent_total,
        target=target if innings_number == 4 else None,
        venue_par_first=venue_par_first,
        venue_par_fourth=venue_par_fourth,
        batting_elo=batting_elo,
        bowling_elo=bowling_elo,
    )
