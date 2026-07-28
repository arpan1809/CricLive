"""Shared constants for feature columns and model keys."""

FEATURE_COLUMNS = [
    "balls_remaining",
    "wickets_remaining",
    "current_score",
    "current_run_rate",
    "target",
    "required_run_rate",
    "runs_needed",
    "rrr_minus_crr",
    "venue_par_score",
    "batting_elo",
    "bowling_elo",
    "score_vs_par",
    "innings_number",
]

TEST_FEATURE_COLUMNS = [
    "innings_number",
    "current_score",
    "wickets_remaining",
    "current_run_rate",
    "match_lead",
    "opponent_total",
    "target",
    "runs_needed",
    "runs_per_wicket_needed",
    "venue_par_first",
    "venue_par_fourth",
    "batting_elo",
    "bowling_elo",
    "balls_bowled_in_innings",
]

MODEL_KEYS = [
    "t20_innings1",
    "t20_innings2",
    "odi_innings1",
    "odi_innings2",
]

TEST_MODEL_KEYS = [
    "test_innings1",
    "test_innings2",
    "test_innings3",
    "test_innings4",
]

ALL_MODEL_KEYS = MODEL_KEYS + TEST_MODEL_KEYS

MATCH_TYPES = {"T20", "ODI", "ODM", "TEST"}

