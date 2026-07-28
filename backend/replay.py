"""Replay a historical Cricsheet match ball-by-ball for demo/testing."""

from __future__ import annotations

import json
from pathlib import Path

from ml.cricsheet import (
    TeamRatings,
    VenueStats,
    delivery_runs,
    extract_winner,
    is_wicket,
    normalize_match_type,
    parse_date,
)
from ml.features import MatchState


class MatchReplayer:
    def __init__(self, json_path: Path) -> None:
        self.path = json_path
        with json_path.open(encoding="utf-8") as f:
            self.data = json.load(f)
        self.info = self.data.get("info", {})
        self.innings_list = self.data.get("innings", [])
        self._frames: list[dict] = []
        self._build_frames()

    @classmethod
    def find_sample_match(cls, data_dir: Path) -> Path | None:
        """Pick a T20/ODI with a clear winner (fast: scan at most 200 files)."""
        candidates = sorted(data_dir.glob("*.json"), reverse=True)[:200]
        for path in candidates:
            try:
                with path.open(encoding="utf-8") as f:
                    data = json.load(f)
                info = data.get("info", {})
                mt = normalize_match_type(info.get("match_type"))
                if mt not in ("T20", "ODI"):
                    continue
                if not extract_winner(info):
                    continue
                if len(data.get("innings", [])) < 2:
                    continue
                return path
            except (json.JSONDecodeError, KeyError):
                continue
        return None

    def _build_frames(self) -> None:
        info = self.info
        match_type = normalize_match_type(info.get("match_type")) or "T20"
        teams = info.get("teams", [])
        venue = info.get("venue") or info.get("city") or "unknown"
        max_overs = int(info.get("overs", 20 if match_type == "T20" else 50))
        max_balls = max_overs * 6

        ratings = TeamRatings()
        venue_stats = VenueStats()

        first_score = 0
        for over in self.innings_list[0].get("overs", []):
            for d in over.get("deliveries", []):
                first_score += delivery_runs(d)

        venue_par = venue_stats.par(venue)

        for inn_idx, innings in enumerate(self.innings_list[:2]):
            batting_team = innings["team"]
            bowling_team = teams[1] if batting_team == teams[0] else teams[0]
            innings_number = inn_idx + 1
            target = first_score + 1 if innings_number == 2 else None

            score = 0
            wickets = 0
            balls = 0

            for over in innings.get("overs", []):
                over_num = over.get("over", 0)
                for delivery in over.get("deliveries", []):
                    runs = delivery_runs(delivery)
                    score += runs
                    balls += 1
                    wicket = is_wicket(delivery)
                    if wicket:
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
                        batting_elo=ratings.get(batting_team),
                        bowling_elo=ratings.get(bowling_team),
                    )

                    self._frames.append({
                        "innings": innings_number,
                        "over": over_num,
                        "ball_in_over": (balls - 1) % 6 + 1,
                        "runs_this_ball": runs,
                        "wicket": wicket,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "score_display": f"{score}/{wickets}",
                        "overs_display": f"{balls // 6}.{balls % 6}",
                        "match_type": match_type,
                        "teams": teams,
                        "venue": venue,
                        "match_name": f"{teams[0]} vs {teams[1]}",
                        "state": state,
                    })

                    if wickets >= 10 or balls >= max_balls:
                        break
                if wickets >= 10 or balls >= max_balls:
                    break

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def get_frame(self, index: int) -> dict | None:
        if 0 <= index < len(self._frames):
            return self._frames[index]
        return None

    @property
    def metadata(self) -> dict:
        return {
            "match_id": self.path.stem,
            "match_name": f"{self.info.get('teams', ['?', '?'])[0]} vs "
            f"{self.info.get('teams', ['?', '?'])[1]}",
            "match_type": normalize_match_type(self.info.get("match_type")),
            "venue": self.info.get("venue"),
            "season": self.info.get("season"),
            "total_frames": self.frame_count,
        }
