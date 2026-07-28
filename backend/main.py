"""CricLive FastAPI backend — live win probability serving."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.live_client import CricketDataClient, enrich_match
from backend.predictor import WinPredictor
from backend.replay import MatchReplayer

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "ml" / "models"))
DATA_DIR = Path(os.getenv("CRICSHEET_DIR", ROOT / "all_json"))
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SEC", "30"))

predictor: WinPredictor
cricket_client: CricketDataClient
replayer: MatchReplayer | None = None
replay_index = 0


def get_replayer() -> MatchReplayer | None:
    global replayer
    if replayer is None:
        sample = MatchReplayer.find_sample_match(DATA_DIR)
        if sample:
            replayer = MatchReplayer(sample)
    return replayer


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, cricket_client
    predictor = WinPredictor(MODELS_DIR)
    cricket_client = CricketDataClient()
    yield


app = FastAPI(title="CricLive Win Probability", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionResponse(BaseModel):
    batting_team: str
    bowling_team: str
    batting_win_pct: float
    bowling_win_pct: float
    model_key: str
    heuristic: bool
    supported: bool = True
    warning: str | None = None
    match_name: str | None = None
    status: str | None = None
    score_display: str | None = None
    overs_display: str | None = None
    features: dict | None = None


def _build_prediction(parsed: dict, match: dict | None = None) -> PredictionResponse:
    if not parsed.get("supported", True):
        teams = (match or {}).get("teams", ["Team A", "Team B"])
        return PredictionResponse(
            batting_team=teams[0] if teams else "",
            bowling_team=teams[1] if len(teams) > 1 else "",
            batting_win_pct=50.0,
            bowling_win_pct=50.0,
            model_key="unsupported",
            heuristic=True,
            supported=False,
            warning=parsed.get("reason", "Format not supported"),
            match_name=parsed.get("match_name"),
            status=parsed.get("status"),
        )

    state = parsed["state"]
    result = predictor.predict(state)
    return PredictionResponse(
        batting_team=parsed["batting_team"],
        bowling_team=parsed["bowling_team"],
        batting_win_pct=result["batting_win_pct"],
        bowling_win_pct=result["bowling_win_pct"],
        model_key=result["model_key"],
        heuristic=result["heuristic"],
        supported=True,
        match_name=parsed.get("match_name") or (match or {}).get("name"),
        status=parsed.get("status") or (match or {}).get("status"),
        score_display=f"{state.current_score}/{state.wickets_lost}",
        overs_display=f"{state.balls_bowled // 6}.{state.balls_bowled % 6}",
        features=result["features"],
    )


async def _ws_send(websocket: WebSocket, data: dict) -> bool:
    """Send JSON over WebSocket; return False if connection is closed."""
    try:
        await websocket.send_json(data)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


@app.get("/health")
async def health():
    rep = get_replayer()
    return {
        "status": "ok",
        "models_loaded": predictor.loaded_keys,
        "replay_available": rep is not None,
    }


@app.get("/live/matches")
async def live_matches(
    filter: str = "all",
    search: str = "",
    limit: int = 40,
):
    try:
        matches = await cricket_client.all_current_matches()
        live = [m for m in matches if m.get("matchStarted") and not m.get("matchEnded")]
        recent = [m for m in matches if m.get("matchEnded")]

        if filter == "live":
            filtered = live
        elif filter == "recent":
            filtered = recent
        else:
            filtered = live + recent

        if search.strip():
            q = search.strip().lower()
            filtered = [
                m
                for m in filtered
                if q in m.get("name", "").lower()
                or any(q in t.lower() for t in m.get("teams", []))
            ]

        filtered = filtered[: max(1, min(limit, 100))]
        enriched = [enrich_match(m) for m in filtered]

        note = None
        if not live and filter != "live":
            note = "No live games right now — showing recent results sorted by date"

        return {
            "matches": enriched,
            "live_count": len(live),
            "recent_count": len(recent),
            "total_fetched": len(matches),
            "note": note,
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/live/predict/{match_id}", response_model=PredictionResponse)
async def predict_live(match_id: str):
    try:
        match = await cricket_client.match_info(match_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    parsed = cricket_client.parse_live_state(match)
    if not parsed:
        raise HTTPException(status_code=404, detail="No score data for match")

    return _build_prediction(parsed, match)


@app.get("/replay/info")
async def replay_info():
    rep = get_replayer()
    if not rep:
        raise HTTPException(status_code=404, detail="No replay match available")
    return rep.metadata


@app.get("/replay/predict", response_model=PredictionResponse)
async def replay_predict(index: int | None = None):
    global replay_index
    rep = get_replayer()
    if not rep:
        raise HTTPException(status_code=404, detail="No replay match available")

    if index is not None:
        replay_index = index
    frame = rep.get_frame(replay_index)
    if not frame:
        raise HTTPException(status_code=404, detail="Frame out of range")

    result = predictor.predict(frame["state"])
    return PredictionResponse(
        batting_team=frame["batting_team"],
        bowling_team=frame["bowling_team"],
        batting_win_pct=result["batting_win_pct"],
        bowling_win_pct=result["bowling_win_pct"],
        model_key=result["model_key"],
        heuristic=result["heuristic"],
        match_name=frame["match_name"],
        status=f"Innings {frame['innings']} — Over {frame['over']}.{frame['ball_in_over']}",
        score_display=frame["score_display"],
        overs_display=frame["overs_display"],
        features=result["features"],
    )


@app.post("/replay/advance")
async def replay_advance(steps: int = 1):
    global replay_index
    rep = get_replayer()
    if not rep:
        raise HTTPException(status_code=404, detail="No replay match available")
    replay_index = min(replay_index + steps, rep.frame_count - 1)
    return {"index": replay_index, "total": rep.frame_count}


@app.websocket("/ws/live/{match_id}")
async def ws_live(websocket: WebSocket, match_id: str):
    await websocket.accept()
    try:
        while True:
            try:
                match = await cricket_client.match_info(match_id)
                parsed = cricket_client.parse_live_state(match)
                if parsed and parsed.get("supported"):
                    result = predictor.predict(parsed["state"])
                    payload = {
                        "batting_team": parsed["batting_team"],
                        "bowling_team": parsed["bowling_team"],
                        "batting_win_pct": result["batting_win_pct"],
                        "bowling_win_pct": result["bowling_win_pct"],
                        "model_key": result["model_key"],
                        "heuristic": result["heuristic"],
                        "supported": True,
                        "match_name": match.get("name"),
                        "status": match.get("status"),
                        "score_display": (
                            f"{parsed['state'].current_score}/"
                            f"{parsed['state'].wickets_lost}"
                        ),
                        "overs_display": (
                            f"{parsed['state'].balls_bowled // 6}."
                            f"{parsed['state'].balls_bowled % 6}"
                        ),
                    }
                elif parsed:
                    payload = {
                        "supported": False,
                        "warning": parsed.get("reason"),
                        "match_name": match.get("name"),
                        "status": match.get("status"),
                    }
                else:
                    payload = {"error": "No score data"}

                if not await _ws_send(websocket, payload):
                    break
            except WebSocketDisconnect:
                break
            except Exception as exc:
                if not await _ws_send(websocket, {"error": str(exc)}):
                    break
            await asyncio.sleep(POLL_INTERVAL)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/replay")
async def ws_replay(websocket: WebSocket, interval: float = 1.5):
    global replay_index
    await websocket.accept()
    rep = get_replayer()
    if not rep:
        await _ws_send(websocket, {"error": "No replay match available"})
        return

    replay_index = 0
    try:
        while replay_index < rep.frame_count:
            frame = rep.get_frame(replay_index)
            if frame:
                result = predictor.predict(frame["state"])
                ok = await _ws_send(websocket, {
                    "index": replay_index,
                    "total": rep.frame_count,
                    "batting_team": frame["batting_team"],
                    "bowling_team": frame["bowling_team"],
                    "batting_win_pct": result["batting_win_pct"],
                    "bowling_win_pct": result["bowling_win_pct"],
                    "model_key": result["model_key"],
                    "heuristic": result["heuristic"],
                    "match_name": frame["match_name"],
                    "status": (
                        f"Innings {frame['innings']} — "
                        f"Over {frame['over']}.{frame['ball_in_over']}"
                        + (" WICKET!" if frame["wicket"] else "")
                        + (f" +{frame['runs_this_ball']}" if frame["runs_this_ball"] else "")
                    ),
                    "score_display": frame["score_display"],
                    "overs_display": frame["overs_display"],
                })
                if not ok:
                    break
            replay_index += 1
            await asyncio.sleep(interval)
        else:
            await _ws_send(websocket, {"done": True})
    except WebSocketDisconnect:
        pass
