"""CricketData.org live score client."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from ml.features import state_from_live_score
from ml.test_features import state_from_live_test

API_BASE = "https://api.cricapi.com/v1"
CACHE_TTL_SEC = 60


def _parse_match_datetime(match: dict) -> datetime:
    gmt = match.get("dateTimeGMT")
    if gmt:
        try:
            return datetime.fromisoformat(gmt.replace("Z", "+00:00"))
        except ValueError:
            pass
    date = match.get("date", "")
    try:
        return datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def _date_label(match: dict) -> str:
    dt = _parse_match_datetime(match)
    if dt == datetime.min.replace(tzinfo=timezone.utc):
        return match.get("date", "Unknown date")

    now = datetime.now(timezone.utc)
    day = dt.date()
    today = now.date()
    if day == today:
        return "Today"
    if day == today.fromordinal(today.toordinal() - 1):
        return "Yesterday"
    return dt.strftime("%a, %b %d")


def enrich_match(match: dict) -> dict:
    enriched = dict(match)
    enriched["date_label"] = _date_label(match)
    enriched["sort_time"] = _parse_match_datetime(match).isoformat()
    enriched["predictable"] = is_supported_format(match)
    fmt = normalize_live_format(match)
    enriched["format_label"] = fmt or (match.get("matchType") or "unknown").upper()
    return enriched


SUPPORTED_FORMATS = {"T20", "ODI", "TEST"}


def _inning_team(inning_str: str) -> str:
    return inning_str.split(" Inning")[0].strip()


def normalize_live_format(match: dict) -> str | None:
    raw = (match.get("matchType") or "").lower()
    name = (match.get("name") or "").lower()
    if raw == "test" or " test" in name or name.endswith(" test"):
        return "TEST"
    if raw in ("t20",):
        return "T20"
    if raw in ("odi", "odm"):
        return "ODI"
    if "t20" in name:
        return "T20"
    if "odi" in name or "one-day" in name:
        return "ODI"
    return None


def is_supported_format(match: dict) -> bool:
    fmt = normalize_live_format(match)
    if fmt is None:
        return False
    scores = match.get("score") or []
    if not scores:
        return False
    if fmt == "TEST":
        return len(scores) >= 1
    return len(scores) <= 2


class CricketDataClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("CRICKETDATA_API_KEY", "")
        self._cache: list[dict] | None = None
        self._cache_at: float = 0.0

    async def _get(self, endpoint: str, **params: Any) -> dict:
        params["apikey"] = self.api_key
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(f"{API_BASE}/{endpoint}", params=params)
            resp.raise_for_status()
            data = resp.json()
        if data.get("status") == "failure":
            raise RuntimeError(data.get("reason", "API failure"))
        return data

    async def current_matches(self, offset: int = 0) -> list[dict]:
        data = await self._get("currentMatches", offset=offset)
        return data.get("data", [])

    async def all_current_matches(self, *, use_cache: bool = True) -> list[dict]:
        now = time.time()
        if use_cache and self._cache and (now - self._cache_at) < CACHE_TTL_SEC:
            return self._cache

        all_rows: list[dict] = []
        offset = 0
        while True:
            data = await self._get("currentMatches", offset=offset)
            batch = data.get("data", [])
            if not batch:
                break
            all_rows.extend(batch)
            total = data.get("info", {}).get("totalRows", 0)
            offset += len(batch)
            if offset >= total or len(batch) < 25:
                break

        all_rows.sort(key=_parse_match_datetime, reverse=True)
        self._cache = all_rows
        self._cache_at = now
        return all_rows

    async def match_info(self, match_id: str) -> dict:
        data = await self._get("match_info", id=match_id)
        return data.get("data", {})

    def parse_live_state(
        self,
        match: dict,
        *,
        venue_par: float = 150.0,
        team_elos: dict[str, float] | None = None,
    ) -> dict | None:
        """Extract match state for T20, ODI, or Test."""
        scores = match.get("score") or []
        if not scores:
            return None

        fmt = normalize_live_format(match)
        if fmt is None:
            return {
                "supported": False,
                "reason": "Unknown match format",
                "match_id": match.get("id"),
                "match_name": match.get("name"),
                "status": match.get("status"),
            }

        elos = team_elos or {}
        teams = match.get("teams") or []

        if fmt == "TEST":
            return self._parse_test_state(match, scores, teams, elos)

        if len(scores) > 2:
            return {
                "supported": False,
                "reason": "Multi-innings limited-overs match not supported",
                "match_id": match.get("id"),
                "match_name": match.get("name"),
                "status": match.get("status"),
            }

        max_overs = 20 if fmt == "T20" else 50
        current = scores[-1]
        batting_team = current.get("team", "")
        inning_str = current.get("inning", "")
        if not batting_team and inning_str:
            batting_team = _inning_team(inning_str)

        innings_number = 1 if len(scores) == 1 else 2
        target = int(scores[0].get("r", 0)) + 1 if innings_number == 2 else None

        bowling_team = ""
        if len(teams) == 2:
            bowling_team = teams[1] if batting_team == teams[0] else teams[0]
            if not batting_team:
                batting_team = teams[0]

        state = state_from_live_score(
            match_type=fmt,
            innings_number=innings_number,
            max_overs=max_overs,
            runs=int(current.get("r", 0)),
            wickets=int(current.get("w", 0)),
            overs=float(current.get("o", 0)),
            target=target,
            venue_par_score=venue_par,
            batting_elo=elos.get(batting_team, 1500.0),
            bowling_elo=elos.get(bowling_team, 1500.0),
        )

        return {
            "supported": True,
            "match_id": match.get("id"),
            "match_name": match.get("name"),
            "status": match.get("status"),
            "venue": match.get("venue"),
            "match_type": fmt,
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "teams": teams,
            "score": scores,
            "state": state,
        }

    def _parse_test_state(
        self,
        match: dict,
        scores: list[dict],
        teams: list[str],
        elos: dict[str, float],
    ) -> dict:
        from collections import defaultdict

        completed: dict[str, list[int]] = defaultdict(list)
        for s in scores[:-1]:
            team = _inning_team(s.get("inning", ""))
            if team:
                completed[team].append(int(s.get("r", 0)))

        current = scores[-1]
        inning_str = current.get("inning", "")
        batting_team = current.get("team") or _inning_team(inning_str)
        innings_number = len(scores)

        bowling_team = ""
        if len(teams) == 2:
            bowling_team = teams[1] if batting_team == teams[0] else teams[0]

        opponent_total = sum(completed[bowling_team])
        batting_prior = sum(completed[batting_team])
        current_runs = int(current.get("r", 0))
        match_lead = batting_prior + current_runs - opponent_total

        target = None
        if innings_number == 4:
            target = opponent_total - batting_prior + 1

        state = state_from_live_test(
            innings_number=innings_number,
            runs=current_runs,
            wickets=int(current.get("w", 0)),
            overs=float(current.get("o", 0)),
            match_lead=match_lead,
            opponent_total=opponent_total,
            target=target,
            batting_elo=elos.get(batting_team, 1500.0),
            bowling_elo=elos.get(bowling_team, 1500.0),
        )

        return {
            "supported": True,
            "match_id": match.get("id"),
            "match_name": match.get("name"),
            "status": match.get("status"),
            "venue": match.get("venue"),
            "match_type": "TEST",
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "teams": teams,
            "score": scores,
            "match_lead": match_lead,
            "state": state,
        }
