# CricLive — Cricket Win Probability Engine

Real-time win probability predictions trained on **12,000+ Cricsheet matches**, served via FastAPI with a React dashboard.

## Architecture

```
Cricsheet JSON → Feature engineering → XGBoost models (T20/ODI × 1st/2nd innings)
                                              ↓
CricketData.org live API → FastAPI → WebSocket/SSE → React win% bar
```

## Features (per ball)

| Feature | Description |
|---------|-------------|
| `balls_remaining` | Legal balls left in innings |
| `wickets_remaining` | Wickets in hand |
| `current_score` | Runs scored |
| `current_run_rate` | Runs per over so far |
| `target` | Chase target (2nd innings) |
| `required_run_rate` | RRR to win |
| `runs_needed` | Runs to win |
| `rrr_minus_crr` | Pressure indicator |
| `venue_par_score` | Historical avg 1st-innings score at venue |
| `batting_elo` / `bowling_elo` | Team strength (chronological Elo) |
| `score_vs_par` | Projected score vs venue par |

**Label:** 1 if batting team won, 0 otherwise. One row per ball → millions of training samples.

## Quick Start

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API key

```bash
cp .env.example .env
# Edit .env with your CricketData.org API key
```

### 3. Train models

```powershell
cd C:\Users\localadmin\Downloads\criclive
$env:PYTHONPATH = "."

# T20/ODI + Test (uses all_json + tests_json)
python scripts/train.py --data-dir all_json --tests-dir tests_json

# Test matches only (908 Cricsheet Tests)
python scripts/train.py --tests-only --tests-dir tests_json
```

For a quick test run:

```bash
python scripts/train.py --data-dir all_json --limit 500
```

### 4. Start backend

```powershell
# Windows
.\scripts\run_backend.ps1

# Or manually
$env:PYTHONPATH = "."   # PowerShell
uvicorn backend.main:app --reload --port 8000
```

### 5. Start frontend

```bash
cd frontend && npm install && npm run dev
```

Open **http://localhost:5173** — the **Demo Replay** tab plays a historical match ball-by-ball with live win% updates.

## Modes

- **Demo Replay** — Replays a Cricsheet match via WebSocket (no API key needed)
- **Live Matches** — Polls CricketData.org every 30s for real matches

## Model evaluation

Training uses a **time-based split** (older seasons → train, recent → test) to avoid Elo leakage. Metrics logged:

- Log loss (primary)
- Brier score
- ROC AUC
- Calibration curve

See `ml/models/metadata.json` after training. Full-dataset results (9,957 matches, 2.9M ball rows):

| Model | Log Loss | Brier | AUC |
|-------|----------|-------|-----|
| T20 innings 1 | 0.602 | 0.206 | 0.744 |
| T20 innings 2 | 0.417 | 0.136 | **0.891** |
| ODI innings 1 | 0.716 | 0.244 | 0.676 |
| ODI innings 2 | 0.433 | 0.138 | **0.888** |

Chase models (innings 2) are strongest — expected, since score-state features are most informative mid-chase.

## Project structure

```
criclive/
├── all_json/           # Cricsheet ball-by-ball data (12k matches)
├── ml/
│   ├── cricsheet.py    # Parse JSON → training rows
│   ├── features.py     # Match state → feature vector
│   ├── constants.py
│   └── models/         # Trained .joblib artifacts
├── scripts/
│   ├── train.py
│   └── build_features.py
├── backend/
│   ├── main.py         # FastAPI + WebSocket
│   ├── live_client.py  # CricketData.org client
│   ├── replay.py       # Historical match replay
│   └── predictor.py    # Model inference
└── frontend/           # React + Vite dashboard
```

## Deployment

| Component | Suggested host |
|-----------|---------------|
| Backend (FastAPI) | Render / Railway free tier |
| Frontend | Vercel |
| Model artifact | ~2–5 MB, load at startup |

Set env vars: `CRICKETDATA_API_KEY`, `MODELS_DIR`, `CORS_ORIGINS`.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Model status |
| GET | `/live/matches` | Current live matches |
| GET | `/live/predict/{id}` | Win% for a live match |
| GET | `/replay/predict` | Win% for replay frame |
| WS | `/ws/replay` | Stream ball-by-ball replay |
| WS | `/ws/live/{id}` | Stream live predictions |

## Model card

- **Algorithm:** XGBoost classifier (logistic regression baseline via `--baseline`)
- **Training data:** Cricsheet ball-by-ball JSON (T20 + ODI only)
- **Split:** Chronological 80/20 by match date
- **Separate models:** T20 innings 1, T20 innings 2, ODI innings 1, ODI innings 2
- **Calibration:** Platt scaling not applied; check calibration curve in metadata
