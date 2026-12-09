"""
Pentagonal Evaluation Model

This script calculates the Pentagonal Score (Quan et al., 2024) for soccer players based on their match
performance metrics.
"""

import warnings

import pandas as pd
from kloppy.domain import (
    CardType,
    DuelResult,
    EventDataset,
    EventType,
    PassResult,
    PassType,
    ShotResult,
    TakeOnResult,
)
from tqdm import tqdm

from config import paths, tournaments
from scripts import event_metrics, match_data

# Filter warnings
warnings.filterwarnings(
    "ignore",
    message="The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.",
    category=FutureWarning,
)

warnings.filterwarnings(
    "ignore",
    message="Boolean Series key will be reindexed to match DataFrame index.",
    category=UserWarning,
)

# Define coefficients
VARIABLES_COEFFICIENTS: dict[str, list[float]] = {
    "goals": [0.299, 0.004, 0.098, -0.115, -0.028],
    "assists": [0.044, 0.041, -0.026, 0.208, -0.019],
    "shots": [0.277, 0.008, 0.060, -0.065, -0.016],
    "shots_on_target": [0.295, 0.019, 0.067, -0.087, -0.034],
    "dribbles": [0.107, -0.056, 0.029, 0.124, 0.010],
    "key_passes": [0.011, 0.058, -0.073, 0.299, -0.016],
    "crosses": [-0.161, -0.109, 0.017, 0.438, -0.049],
    "passes": [0.039, 0.119, 0.174, 0.096, -0.024],
    "passing_accuracy": [-0.021, 0.397, -0.149, -0.055, -0.011],
    "short_passes": [0.043, 0.141, 0.141, 0.095, -0.009],
    "short_passing_accuracy": [-0.043, 0.320, -0.059, -0.044, -0.045],
    "long_passes": [0.000, -0.068, 0.345, 0.076, -0.116],
    "long_passing_accuracy": [0.100, 0.331, -0.204, -0.060, 0.050],
    "balls_recovered": [-0.103, -0.010, -0.019, 0.106, 0.308],
    "tackles": [-0.032, -0.040, 0.154, -0.005, 0.164],
    "clearances": [0.112, -0.106, 0.417, -0.207, -0.132],
    "fouls_committed": [0.116, -0.081, -0.043, -0.125, 0.471],
    "yellow_cards": [-0.042, 0.039, -0.194, -0.032, 0.505],
    "red_cards": [0.090, -0.164, 0.336, -0.071, -0.098],
}

# Variance explained by each factor after rotation (Table 5). Each factor is weighted by its share of the total
# variance explained by the five factors (74.155%)
ROTATED_VARIANCE: dict[str, float] = {
    "F1": 19.934,
    "F2": 15.144,
    "F3": 15.133,
    "F4": 13.752,
    "F5": 10.191,
}
TOTAL_ROTATED_VARIANCE = 74.155

FACTOR_COEFFICIENTS: dict[str, float] = {
    factor: variance / TOTAL_ROTATED_VARIANCE for factor, variance in ROTATED_VARIANCE.items()
}

FACTOR_VARIABLES_DF = pd.DataFrame.from_dict(
    VARIABLES_COEFFICIENTS,
    orient="index",
    columns=list(FACTOR_COEFFICIENTS.keys()),
)


def extract_player_metrics(
    dataset: EventDataset,
    players_info_df: pd.DataFrame,
) -> dict[str, dict[str, str | int]]:
    """
    Extract player metrics needed for Pentagonal Evaluation Model calculation.

    Args:
        dataset: The dataset containing match events and player information.
        players_info_df: DataFrame containing player information.

    Returns:
        A dictionary mapping player names to their metrics.
    """
    player_metrics: dict[str, dict] = {}

    # Get player position mapping
    players_position_dict = match_data.get_players_position_group(dataset)

    for idx, player_name in enumerate(players_info_df["player_name"]):
        # Get specific player event data
        player_dataset = dataset.filter(
            lambda event, player_name=player_name: (
                False if not hasattr(event.player, "name") else event.player.name == player_name
            )
        )

        # Get nickname, team and minutes from players_info_df
        player_nickname = players_info_df.at[idx, "nickname"]
        player_team = players_info_df.at[idx, "team_name"]
        player_minutes = players_info_df.at[idx, "minutes_played"]

        # Attacking metrics
        goals = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            ShotResult.GOAL,
        )
        assists = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.ASSIST,
        )
        shots = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
        )
        shots_on_target = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            [ShotResult.GOAL, ShotResult.SAVED],
        )
        dribbles = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.TAKE_ON,
            TakeOnResult.COMPLETE,
        )
        key_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.SHOT_ASSIST,
        )
        # Crosses and passes are attempts, as in the paper, whose accuracies are computed apart
        crosses = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            qualifier_filter=PassType.CROSS,
        )

        # Distribution metrics
        passes = event_metrics.calculate_metric_for_player_dataset(player_dataset, EventType.PASS)
        completed_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
        )
        passing_accuracy = completed_passes / passes if passes > 0 else None

        short_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            qualifier_filter=PassType.LONG_BALL,
            exclude_qualifier=True,
        )
        completed_short_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.LONG_BALL,
            exclude_qualifier=True,
        )
        short_passing_accuracy = completed_short_passes / short_passes if short_passes > 0 else None

        long_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            qualifier_filter=PassType.LONG_BALL,
        )
        completed_long_passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.LONG_BALL,
        )
        long_passing_accuracy = completed_long_passes / long_passes if long_passes > 0 else None

        # Defensive metrics
        balls_recovered = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.RECOVERY,
        )
        tackles = event_metrics.calculate_tackles_for_dataset(player_dataset, DuelResult.WON)
        clearances = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.CLEARANCE,
        )
        fouls_committed = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.FOUL_COMMITTED,
        )
        yellow_cards = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.CARD,
            card_filter=CardType.FIRST_YELLOW,
        )
        red_cards = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.CARD,
            card_filter=[CardType.SECOND_YELLOW, CardType.RED],
        )

        player_metrics[player_name] = {  # type: ignore
            "nickname": player_nickname,
            "team": player_team,
            "position": players_position_dict[player_name],
            "minutes_played": player_minutes,
            "goals": goals,
            "assists": assists,
            "shots": shots,
            "shots_on_target": shots_on_target,
            "dribbles": dribbles,
            "key_passes": key_passes,
            "crosses": crosses,
            "passes": passes,
            "passing_accuracy": passing_accuracy,
            "short_passes": short_passes,
            "short_passing_accuracy": short_passing_accuracy,
            "long_passes": long_passes,
            "long_passing_accuracy": long_passing_accuracy,
            "balls_recovered": balls_recovered,
            "tackles": tackles,
            "clearances": clearances,
            "fouls_committed": fouls_committed,
            "yellow_cards": yellow_cards,
            "red_cards": red_cards,
        }

    return player_metrics


def standardize_player_metrics(player_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the model variables with the mean and standard deviation of the tournament.

    The coefficients of the Pentagonal Evaluation Model apply to standardized variables, so each variable of each
    player and match is converted to a z-score using all the outfield player-match records of the tournament. A
    passing accuracy without attempted passes is set to the mean, that is, a z-score of 0.

    Args:
        player_metrics_df: DataFrame with the metrics of each outfield player in each match of a tournament.

    Returns:
        A DataFrame with the standardized variables.
    """
    variables_df = player_metrics_df[FACTOR_VARIABLES_DF.index].astype(float)
    standard_deviations = variables_df.std().replace(0, 1)

    return ((variables_df - variables_df.mean()) / standard_deviations).fillna(0.0)


def calculate_players_pentagonal_score(player_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the Pentagonal Score of each outfield player in each match of a tournament.

    Goalkeepers are excluded, since the model was built for forwards, midfielders and defenders only.

    Args:
        player_metrics_df: DataFrame with the metrics of each player in each match of a tournament.

    Returns:
        A DataFrame with the factor scores and the Pentagonal Score of each outfield player in each match.
    """
    pentagonal_scores_df = player_metrics_df[player_metrics_df["position"] != "Goalkeeper"].reset_index(drop=True)

    factor_scores_df = standardize_player_metrics(pentagonal_scores_df) @ FACTOR_VARIABLES_DF
    factor_scores_df.columns = [factor.lower() for factor in FACTOR_VARIABLES_DF.columns]
    pentagonal_score = sum(factor_scores_df[factor.lower()] * weight for factor, weight in FACTOR_COEFFICIENTS.items())

    # Insert the score and the factor scores after the position column
    position_index = pentagonal_scores_df.columns.get_loc("position")
    pentagonal_scores_df.insert(position_index + 1, "pentagonal_score", pentagonal_score)
    for offset, factor in enumerate(factor_scores_df.columns, start=2):
        pentagonal_scores_df.insert(position_index + offset, factor, factor_scores_df[factor])

    return pentagonal_scores_df


def get_match_player_metrics(match_id: int) -> pd.DataFrame:
    """
    Obtain the Pentagonal Evaluation Model metrics for all players in a given match.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        DataFrame containing the metrics of each player in the match.
    """
    # Load players info and match data
    players_info_df = match_data.get_players_info(match_id)
    dataset = match_data.load_match_data(match_id)

    # Extract player metrics
    player_metrics = extract_player_metrics(dataset, players_info_df)

    player_metrics_df = pd.DataFrame.from_dict(player_metrics, orient="index").rename_axis("player").reset_index()
    player_metrics_df.insert(0, "match_id", match_id)

    return player_metrics_df


def get_tournament_pentagonal_scores(tournament: dict) -> pd.DataFrame:
    """
    Obtain Pentagonal Scores for all players in a given tournament.

    The metrics of all matches are collected first, since the variables are standardized with the mean and standard
    deviation of the whole tournament before computing the score of each player in each match.

    Args:
        tournament: A dictionary containing competition and season IDs.

    Returns:
        DataFrame containing Pentagonal Scores for each player in the tournament.
    """
    # Get all match IDs for the tournament
    match_ids = tournaments.get_all_match_ids(tournament)

    # Collect the metrics of each player in each match of the tournament
    all_matches_metrics_df = pd.concat(
        [
            get_match_player_metrics(match_id)
            for match_id in tqdm(
                match_ids, desc=f"Calculating Pentagonal Scores for matches in {tournament['label']}", ncols=150
            )
        ],
        ignore_index=True,
    )

    # Calculate the Pentagonal Score of each outfield player in each match
    all_matches_pentagonal_scores_df = calculate_players_pentagonal_score(all_matches_metrics_df)

    # Save match Pentagonal Scores to CSV
    for match_id, match_pentagonal_scores_df in all_matches_pentagonal_scores_df.groupby("match_id"):
        match_pentagonal_scores_df = (
            match_pentagonal_scores_df.drop(columns="match_id")
            .sort_values("pentagonal_score", ascending=False)
            .reset_index(drop=True)
        )
        match_pentagonal_scores_df.insert(0, "rank", range(1, len(match_pentagonal_scores_df) + 1))
        match_filename = (
            paths.PENTAGONAL_SCORE_OUTPUT_DIR / tournament["label"] / f"match_{match_id}_pentagonal_scores.csv"
        )
        match_pentagonal_scores_df.to_csv(match_filename, index=False)

    # Aggregate Pentagonal Scores for players across all matches in the tournament
    tournament_pentagonal_scores_df = (
        all_matches_pentagonal_scores_df.groupby(
            ["player", "nickname", "team"],
            as_index=False,
        )
        .agg(
            {
                "position": lambda x: x.mode().loc[0],
                "pentagonal_score": "sum",
                "f1": "sum",
                "f2": "sum",
                "f3": "sum",
                "f4": "sum",
                "f5": "sum",
                "minutes_played": "sum",
                "goals": "sum",
                "assists": "sum",
                "shots": "sum",
                "shots_on_target": "sum",
                "dribbles": "sum",
                "key_passes": "sum",
                "crosses": "sum",
                "passes": "sum",
                "passing_accuracy": "mean",
                "short_passes": "sum",
                "short_passing_accuracy": "mean",
                "long_passes": "sum",
                "long_passing_accuracy": "mean",
                "balls_recovered": "sum",
                "tackles": "sum",
                "clearances": "sum",
                "fouls_committed": "sum",
                "yellow_cards": "sum",
                "red_cards": "sum",
            }
        )
        .sort_values("pentagonal_score", ascending=False)
        .reset_index(drop=True)
    )

    # Add rank column
    tournament_pentagonal_scores_df.insert(0, "rank", range(1, len(tournament_pentagonal_scores_df) + 1))

    # Add matches played column
    player_team_counts = all_matches_pentagonal_scores_df.value_counts(["player", "nickname", "team"]).reset_index(
        name="matches_played"
    )
    tournament_pentagonal_scores_df = pd.merge(
        tournament_pentagonal_scores_df, player_team_counts, how="left", on=["player", "nickname", "team"]
    )

    # Save tournament Pentagonal Scores to CSV
    tournament_filename = paths.PENTAGONAL_SCORE_OUTPUT_DIR / f"{tournament['label']}_pentagonal_scores.csv"
    tournament_pentagonal_scores_df.to_csv(tournament_filename, index=False)

    return tournament_pentagonal_scores_df


def main():
    # Calculate Pentagonal Scores for National Team Tournaments
    for tournament in tqdm(
        tournaments.NATIONAL_TEAM_TOURNAMENTS,
        desc="Processing National Team Tournaments",
        ncols=150,
    ):
        get_tournament_pentagonal_scores(tournament)

    # Calculate Pentagonal Scores for European Club Leagues
    for tournament in tqdm(
        tournaments.EUROPEAN_CLUB_LEAGUES,
        desc="Processing European Club Leagues",
        ncols=150,
    ):
        get_tournament_pentagonal_scores(tournament)


if __name__ == "__main__":
    main()
