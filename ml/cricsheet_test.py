"""Parse Cricsheet Test JSON and build ball-by-ball training rows."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from ml.cricsheet import (
    TeamRatings,
    delivery_runs,
    extract_winner,
    is_wicket,
    parse_date,
)
from ml.test_features import TestMatchState


@dataclass
class TestVenueStats:
    first_innings: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )
    fourth_innings: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def record_first(self, venue: str, score: int) -> None:
        self.first_innings[venue].append(score)

    def record_fourth(self, venue: str, score: int) -> None:
        self.fourth_innings[venue].append(score)

    def par_first(self, venue: str, default: float = 300.0) -> float:
        scores = self.first_innings.get(venue, [])
        return sum(scores) / len(scores) if scores else default

    def par_fourth(self, venue: str, default: float = 250.0) -> float:
        scores = self.fourth_innings.get(venue, [])
        return sum(scores) / len(scores) if scores else default


def innings_final_score(overs: list[dict]) -> tuple[int, int, int]:
    """Return (runs, wickets, balls)."""
    score, wickets, balls = 0, 0, 0
    for over in overs:
        for d in over.get("deliveries", []):
            score += delivery_runs(d)
            balls += 1
            if is_wicket(d):
                wickets += 1
    return score, wickets, balls


def process_test_match_file(
    path: Path,
    ratings: TeamRatings,
    venue_stats: TestVenueStats,
) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    if (info.get("match_type") or "").upper() != "TEST":
        return []

    teams = info.get("teams", [])
    if len(teams) != 2:
        return []

    winner = extract_winner(info)
    if not winner:
        return []

    venue = info.get("venue") or info.get("city") or "unknown"
    season = info.get("season", "")
    match_date = parse_date(info.get("dates", []))
    innings_list = data.get("innings", [])
    if len(innings_list) < 2:
        return []

    completed: dict[str, list[int]] = {teams[0]: [], teams[1]: []}
    venue_par_first = venue_stats.par_first(venue)
    venue_par_fourth = venue_stats.par_fourth(venue)

    rows: list[dict[str, Any]] = []

    for inn_idx, innings in enumerate(innings_list):
        batting_team = innings["team"]
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]
        innings_number = inn_idx + 1
        label = 1 if winner == batting_team else 0

        opponent_total = sum(completed[bowling_team])
        batting_prior = sum(completed[batting_team])

        target: int | None = None
        if innings_number == 4:
            target = opponent_total - batting_prior + 1

        batting_elo = ratings.get(batting_team)
        bowling_elo = ratings.get(bowling_team)

        score, wickets, balls = 0, 0, 0

        for over in innings.get("overs", []):
            for delivery in over.get("deliveries", []):
                runs = delivery_runs(delivery)
                score += runs
                balls += 1
                if is_wicket(delivery):
                    wickets += 1

                match_lead = (batting_prior + score) - opponent_total

                state = TestMatchState(
                    innings_number=innings_number,
                    balls_bowled=balls,
                    wickets_lost=wickets,
                    current_score=score,
                    match_lead=match_lead,
                    opponent_total=opponent_total,
                    target=target,
                    venue_par_first=venue_par_first,
                    venue_par_fourth=venue_par_fourth,
                    batting_elo=batting_elo,
                    bowling_elo=bowling_elo,
                )
                row = state.to_features()
                row["label"] = label
                row["match_type"] = "TEST"
                row["match_id"] = path.stem
                row["season"] = season
                row["match_date"] = match_date.isoformat()
                row["batting_team"] = batting_team
                rows.append(row)

                if wickets >= 10:
                    break
            if wickets >= 10:
                break

        inn_runs, _, _ = innings_final_score(innings.get("overs", []))
        completed[batting_team].append(inn_runs)
        if innings_number == 1:
            venue_stats.record_first(venue, inn_runs)
        elif innings_number == 4:
            venue_stats.record_fourth(venue, inn_runs)

    loser = teams[1] if winner == teams[0] else teams[0]
    ratings.update(winner, loser)
    return rows


def iter_test_training_rows(
    data_dir: Path,
    *,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    ratings = TeamRatings()
    venue_stats = TestVenueStats()

    files = sorted(data_dir.glob("*.json"))
    if limit:
        files = files[:limit]

    dated: list[tuple[datetime, Path]] = []
    for path in files:
        try:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
            info = data.get("info", {})
            if (info.get("match_type") or "").upper() != "TEST":
                continue
            if not extract_winner(info):
                continue
            if len(data.get("innings", [])) < 2:
                continue
            dated.append((parse_date(info.get("dates", [])), path))
        except (json.JSONDecodeError, KeyError):
            continue

    dated.sort(key=lambda x: x[0])

    for _, path in dated:
        yield from process_test_match_file(path, ratings, venue_stats)


def build_test_feature_dataframe(data_dir: Path, limit: int | None = None):
    import pandas as pd

    rows = list(iter_test_training_rows(data_dir, limit=limit))
    if not rows:
        raise RuntimeError(f"No Test training rows from {data_dir}")
    return pd.DataFrame(rows)
