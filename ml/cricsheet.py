"""Parse Cricsheet JSON and build ball-by-ball training rows."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from ml.constants import MATCH_TYPES
from ml.features import MatchState


@dataclass
class TeamRatings:
    elo: dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 1500.0))
    k: float = 32.0

    def expected(self, a: str, b: str) -> float:
        return 1.0 / (1.0 + 10 ** ((self.elo[b] - self.elo[a]) / 400.0))

    def update(self, winner: str, loser: str) -> None:
        exp_w = self.expected(winner, loser)
        self.elo[winner] += self.k * (1.0 - exp_w)
        self.elo[loser] += self.k * (0.0 - (1.0 - exp_w))

    def get(self, team: str) -> float:
        return self.elo[team]


@dataclass
class VenueStats:
    first_innings_scores: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def record(self, venue: str, score: int) -> None:
        self.first_innings_scores[venue].append(score)

    def par(self, venue: str, default: float = 150.0) -> float:
        scores = self.first_innings_scores.get(venue, [])
        if not scores:
            return default
        return sum(scores) / len(scores)


def parse_date(dates: list[str]) -> datetime:
    if not dates:
        return datetime.min
    try:
        return datetime.strptime(dates[0], "%Y-%m-%d")
    except ValueError:
        return datetime.min


def normalize_match_type(raw: str | None) -> str | None:
    if not raw:
        return None
    upper = raw.upper()
    if upper == "ODM":
        return "ODI"
    if upper in MATCH_TYPES:
        return upper
    return None


def delivery_runs(delivery: dict[str, Any]) -> int:
    return int(delivery.get("runs", {}).get("total", 0))


def is_wicket(delivery: dict[str, Any]) -> bool:
    wickets = delivery.get("wickets")
    if not wickets:
        return False
    for w in wickets:
        kind = w.get("kind", "")
        if kind not in ("retired hurt", "retired out", "absent hurt"):
            return True
    return False


def innings_total_runs(overs: list[dict]) -> int:
    total = 0
    for over in overs:
        for d in over.get("deliveries", []):
            total += delivery_runs(d)
    return total


def extract_winner(info: dict[str, Any]) -> str | None:
    outcome = info.get("outcome", {})
    if "winner" in outcome:
        return outcome["winner"]
    if "result" in outcome and outcome["result"] == "tie":
        return None
    return None


def process_match_file(
    path: Path,
    ratings: TeamRatings,
    venue_stats: VenueStats,
) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    match_type = normalize_match_type(info.get("match_type"))
    if match_type not in ("T20", "ODI"):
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
    max_overs = int(info.get("overs", 20 if match_type == "T20" else 50))
    max_balls = max_overs * 6

    innings_list = data.get("innings", [])
    if len(innings_list) < 2:
        return []

    first_innings_score = innings_total_runs(innings_list[0].get("overs", []))
    venue_par = venue_stats.par(venue)

    rows: list[dict[str, Any]] = []

    for inn_idx, innings in enumerate(innings_list[:2]):
        batting_team = innings["team"]
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]
        innings_number = inn_idx + 1

        label = 1 if winner == batting_team else 0

        target: int | None = None
        if innings_number == 2:
            target = first_innings_score + 1

        batting_elo = ratings.get(batting_team)
        bowling_elo = ratings.get(bowling_team)

        score = 0
        wickets = 0
        balls = 0

        for over in innings.get("overs", []):
            for delivery in over.get("deliveries", []):
                runs = delivery_runs(delivery)
                score += runs
                balls += 1
                if is_wicket(delivery):
                    wickets += 1

                state = MatchState(
                    format=match_type,
                    innings_number=innings_number,
                    max_overs=max_overs,
                    balls_bowled=balls,
                    wickets_lost=wickets,
                    current_score=score,
                    target=target,
                    venue_par_score=venue_par,
                    batting_elo=batting_elo,
                    bowling_elo=bowling_elo,
                )
                row = state.to_features()
                row["label"] = label
                row["match_type"] = match_type
                row["innings_number"] = innings_number
                row["match_id"] = path.stem
                row["season"] = season
                row["match_date"] = match_date.isoformat()
                row["batting_team"] = batting_team
                rows.append(row)

                if wickets >= 10 or balls >= max_balls:
                    break
            if wickets >= 10 or balls >= max_balls:
                break

    loser = teams[1] if winner == teams[0] else teams[0]
    ratings.update(winner, loser)
    venue_stats.record(venue, first_innings_score)

    return rows


def iter_training_rows(
    data_dir: Path,
    *,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Chronologically process matches to avoid Elo leakage."""
    ratings = TeamRatings()
    venue_stats = VenueStats()

    files = sorted(data_dir.glob("*.json"))
    if limit:
        files = files[:limit]

    # Sort by date from file metadata (read season/date headers only)
    dated: list[tuple[datetime, Path]] = []
    for path in files:
        try:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
            info = data.get("info", {})
            match_type = normalize_match_type(info.get("match_type"))
            if match_type not in ("T20", "ODI"):
                continue
            if not extract_winner(info):
                continue
            dated.append((parse_date(info.get("dates", [])), path))
        except (json.JSONDecodeError, KeyError):
            continue

    dated.sort(key=lambda x: x[0])

    for _, path in dated:
        rows = process_match_file(path, ratings, venue_stats)
        yield from rows


def build_feature_dataframe(data_dir: Path, limit: int | None = None):
    import pandas as pd

    rows = list(iter_training_rows(data_dir, limit=limit))
    if not rows:
        raise RuntimeError(f"No training rows from {data_dir}")
    return pd.DataFrame(rows)
