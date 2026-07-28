"""Model loading and inference."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from ml.constants import FEATURE_COLUMNS, MODEL_KEYS, TEST_FEATURE_COLUMNS, TEST_MODEL_KEYS
from ml.features import MatchState, model_key_for_state
from ml.test_features import TestMatchState, model_key_for_test_state


class WinPredictor:
    def __init__(self, models_dir: Path | str = "ml/models") -> None:
        self.models_dir = Path(models_dir)
        self._models: dict[str, dict] = {}
        self._load_models()

    def _load_models(self) -> None:
        for key in MODEL_KEYS + TEST_MODEL_KEYS:
            path = self.models_dir / f"{key}.joblib"
            if path.exists():
                self._models[key] = joblib.load(path)

    @property
    def ready(self) -> bool:
        return len(self._models) > 0

    @property
    def loaded_keys(self) -> list[str]:
        return list(self._models.keys())

    def predict(self, state: MatchState | TestMatchState) -> dict:
        if isinstance(state, TestMatchState):
            return self._predict_test(state)
        return self._predict_limited_overs(state)

    def _predict_limited_overs(self, state: MatchState) -> dict:
        key = model_key_for_state(state)
        artifact = self._models.get(key)
        if artifact is None:
            return self._heuristic_limited_overs(state, key)

        model = artifact["model"]
        features = artifact.get("features", FEATURE_COLUMNS)
        X = np.array([[state.to_features()[f] for f in features]])
        prob_batting = float(model.predict_proba(X)[0, 1])

        return {
            "batting_win_pct": round(prob_batting * 100, 1),
            "bowling_win_pct": round((1 - prob_batting) * 100, 1),
            "model_key": key,
            "features": state.to_features(),
            "heuristic": False,
        }

    def _predict_test(self, state: TestMatchState) -> dict:
        key = model_key_for_test_state(state)
        artifact = self._models.get(key)
        if artifact is None:
            return self._heuristic_test(state, key)

        model = artifact["model"]
        features = artifact.get("features", TEST_FEATURE_COLUMNS)
        X = np.array([[state.to_features()[f] for f in features]])
        prob_batting = float(model.predict_proba(X)[0, 1])

        return {
            "batting_win_pct": round(prob_batting * 100, 1),
            "bowling_win_pct": round((1 - prob_batting) * 100, 1),
            "model_key": key,
            "features": state.to_features(),
            "heuristic": False,
        }

    def _heuristic_limited_overs(self, state: MatchState, key: str) -> dict:
        if state.innings_number == 2 and state.target is not None:
            runs_needed = max(0, state.target - state.current_score)
            if runs_needed == 0:
                prob = 0.99
            elif state.wickets_remaining <= 0:
                prob = 0.01
            elif state.balls_remaining <= 0:
                prob = 0.01 if runs_needed > 0 else 0.99
            else:
                pressure = state.required_run_rate - state.current_run_rate
                wicket_factor = state.wickets_remaining / 10.0
                prob = 0.5 - pressure * 0.08 + (wicket_factor - 0.5) * 0.1
                prob = max(0.02, min(0.98, prob))
        else:
            par_diff = state.score_vs_par
            wicket_factor = state.wickets_remaining / 10.0
            progress = state.balls_bowled / max(1, state.max_balls)
            prob = 0.5 + par_diff * 0.005 + (wicket_factor - 0.5) * 0.15 * progress
            prob = max(0.05, min(0.95, prob))

        return {
            "batting_win_pct": round(prob * 100, 1),
            "bowling_win_pct": round((1 - prob) * 100, 1),
            "model_key": key if key != "unsupported" else "heuristic",
            "features": state.to_features(),
            "heuristic": True,
        }

    def _heuristic_test(self, state: TestMatchState, key: str) -> dict:
        if state.innings_number == 4 and state.target is not None:
            runs_needed = max(0, state.target - state.current_score)
            if runs_needed == 0:
                prob = 0.99
            elif state.wickets_remaining <= 0:
                prob = 0.01
            else:
                rpw = runs_needed / state.wickets_remaining
                prob = 0.5 - (rpw - 30) * 0.015 + (state.wickets_remaining - 5) * 0.04
                prob = max(0.02, min(0.98, prob))
        else:
            lead_factor = state.match_lead / 100.0
            wicket_factor = state.wickets_remaining / 10.0
            prob = 0.5 + lead_factor * 0.08 + (wicket_factor - 0.5) * 0.12
            prob = max(0.05, min(0.95, prob))

        return {
            "batting_win_pct": round(prob * 100, 1),
            "bowling_win_pct": round((1 - prob) * 100, 1),
            "model_key": key,
            "features": state.to_features(),
            "heuristic": True,
        }
