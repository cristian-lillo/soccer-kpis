"""Shared helpers for score processing and playing-time filters."""

import pandas as pd

from config import tournaments

# Output folder, file suffix and display names of each type of score
SCORE_TYPES = {
    "total": {"directory": "", "suffix": "total", "short_name": "totales", "title_suffix": ""},
    "per_90": {"directory": "per_90", "suffix": "per_90", "short_name": "P90", "title_suffix": " por 90 Minutos"},
    "per_match": {
        "directory": "per_match",
        "suffix": "per_match",
        "short_name": "por partido",
        "title_suffix": " por Partido",
    },
}


def get_min_minutes_threshold(tournament: dict[str, str | int]) -> int:
    """Return the minimum minutes used for the tournament's player population."""
    return 90 * 2 if tournament in tournaments.NATIONAL_TEAM_TOURNAMENTS else 90 * 5


def filter_players_by_minutes(
    df: pd.DataFrame,
    tournament: dict[str, str | int],
) -> pd.DataFrame:
    """Keep the same minimum-playing-time population used in comparisons."""
    return df[df["minutes_played"] >= get_min_minutes_threshold(tournament)].copy()


def aggregate_player_scores(df: pd.DataFrame, performance_score_column: str) -> pd.DataFrame:
    """
    Combine into a single row the scores of a player who played for more than one team in a tournament.

    Players are grouped by their full name, since different players can share the same nickname.
    """
    return df.groupby(["player", "nickname"], as_index=False).agg(
        {
            performance_score_column: "sum",
            "minutes_played": "sum",
            "matches_played": "sum",
        }
    )


def normalize_performance_scores(
    df: pd.DataFrame,
    performance_score_column: str,
    score_type: str = "total",
) -> pd.DataFrame:
    """Normalize model scores and optionally convert them to a per-90 or per-match rate."""
    normalized_df = df.copy().rename(columns={performance_score_column: "performance_score"})

    if score_type == "per_90":
        normalized_df["performance_score"] = (
            normalized_df["performance_score"] / normalized_df["minutes_played"]
        ) * 90.0
    elif score_type == "per_match":
        normalized_df["performance_score"] = normalized_df["performance_score"] / normalized_df["matches_played"]

    min_score = normalized_df["performance_score"].min()
    max_score = normalized_df["performance_score"].max()
    if max_score == min_score:
        normalized_df["normalized_score"] = 0.0
    else:
        normalized_df["normalized_score"] = (normalized_df["performance_score"] - min_score) / (max_score - min_score)

    # Players with the same score are ranked by fewer minutes played, since they reached the score in less time,
    # and then by name, so the ranking does not depend on the order of the data
    normalized_df = normalized_df.sort_values(
        by=["normalized_score", "minutes_played", "player"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    normalized_df["normalized_rank"] = range(1, len(normalized_df) + 1)
    return normalized_df
