"""
Module to calculate the EA Sports Player Performance Index (PPI) for any match and player.
"""

import math
import warnings

import numpy as np
import pandas as pd
from kloppy.domain import (
    CardType,
    DuelResult,
    EventDataset,
    EventType,
    InterceptionResult,
    PassResult,
    PassType,
    ShotResult,
    TakeOnResult,
)
from tqdm import tqdm

from config import paths, tournaments
from scripts import event_metrics, match_data

# Ignore specific warnings for cleaner output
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

# Coefficients of the shot rate model (expected shots of a team in a match). The "opposition" coefficients measure
# how the actions of the opponent change the expected shots of the team
MODEL_COEFFICIENTS = {
    "crosses": 0.519,
    "dribbles": 0.118,
    "passes": 0.034,
    "opp_interceptions": -0.024,
    "opp_yellows": 0.253,
    "opp_reds": 1.023,
    "opp_tackle_win_ratio": -0.170,
    "opp_clearances": -0.017,
    "constant": 6.463,
}

# Player actions that change the expected shots of their own team, and of the opponent
OWN_SHOT_RATE_ACTIONS = {"crosses": "crosses", "dribbles": "dribbles", "passes": "passes"}
OPPONENT_SHOT_RATE_ACTIONS = {
    "interceptions": "opp_interceptions",
    "yellow_cards": "opp_yellows",
    "red_cards": "opp_reds",
    "clearances": "opp_clearances",
}

# Upper limit of goals per team when computing the expected points of a match
MAX_GOALS = 20

# Player actions saved in the output files
PLAYER_ACTION_COLUMNS = [
    "crosses",
    "dribbles",
    "passes",
    "interceptions",
    "yellow_cards",
    "red_cards",
    "clearances",
    "tackles_won",
    "tackles_lost",
]

POINTS = {"WIN": 3, "DRAW": 1, "LOSS": 0, "PER_GAME": 1.34, "PER_GOAL": 1.039, "PER_ASSIST": 1.039}

CLEAN_SHEET_POINTS = {"Goalkeeper": 0.585, "Defender": 0.364, "Midfielder": 0.150, "Attacker": 0.071}

INDEX_WEIGHTS = {"I1": 0.25, "I2": 0.375, "I3": 0.125, "I4": 0.125, "I5": 0.0625, "I6": 0.0625}


def count_action_metrics(dataset: EventDataset) -> dict[str, int]:
    """
    Count the actions of the shot rate model in a player or team dataset.

    Args:
        dataset: The event dataset of a player or a team.

    Returns:
        A dictionary mapping each action to its count.
    """
    return {
        "crosses": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.CROSS,
        ),
        "dribbles": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.TAKE_ON,
            TakeOnResult.COMPLETE,
        ),
        "passes": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.PASS,
            PassResult.COMPLETE,
        ),
        "interceptions": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.INTERCEPTION,
            InterceptionResult.SUCCESS,
        ),
        "yellow_cards": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.CARD,
            card_filter=CardType.FIRST_YELLOW,
        ),
        "red_cards": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.CARD,
            card_filter=[CardType.SECOND_YELLOW, CardType.RED],
        ),
        "clearances": event_metrics.calculate_metric_for_player_dataset(
            dataset,
            EventType.CLEARANCE,
        ),
        "tackles_won": event_metrics.calculate_tackles_for_dataset(dataset, DuelResult.WON),
        "tackles_lost": event_metrics.calculate_tackles_for_dataset(dataset, DuelResult.LOST),
    }


def calculate_tackle_win_ratio(won_tackles: int, lost_tackles: int) -> float:
    """
    Calculate the tackle win ratio for a team: tackles won divided by tackles lost.

    Args:
        won_tackles: Number of tackles won by the team.
        lost_tackles: Number of tackles lost by the team.

    Returns:
        The tackle win ratio as a float rounded to two decimal places.
    """
    # Handle division by zero: if no tackles were lost, return a ratio of 1.0
    if lost_tackles == 0:
        return 1.0
    else:
        return round(won_tackles / lost_tackles, 2)


def calculate_expected_shots(team: dict, opponent: dict) -> float:
    """Calculate the expected shots of a team with the shot rate model, from the actions of both teams."""
    return (
        MODEL_COEFFICIENTS["constant"]
        + sum(MODEL_COEFFICIENTS[coefficient] * team[action] for action, coefficient in OWN_SHOT_RATE_ACTIONS.items())
        + sum(
            MODEL_COEFFICIENTS[coefficient] * opponent[action]
            for action, coefficient in OPPONENT_SHOT_RATE_ACTIONS.items()
        )
        + MODEL_COEFFICIENTS["opp_tackle_win_ratio"] * opponent["tackle_win_ratio"]
    )


def calculate_poisson_probabilities(rate: float) -> np.ndarray:
    """Calculate the probabilities of scoring 0 to MAX_GOALS goals with a Poisson distribution."""
    rate = max(rate, 1e-6)
    return np.array([math.exp(-rate + goals * math.log(rate) - math.lgamma(goals + 1)) for goals in range(MAX_GOALS + 1)])


def calculate_expected_points_derivatives(team_rate: float, opponent_rate: float) -> tuple[float, float]:
    """
    Calculate how the expected league points of a team change with the expected goals of each team.

    The goals of both teams follow independent Poisson distributions, and the expected points are three times the
    probability of winning plus the probability of drawing.

    Args:
        team_rate: Expected goals of the team.
        opponent_rate: Expected goals of the opponent.

    Returns:
        The derivatives of the expected points with respect to the expected goals of the team and of the opponent.
    """
    team_probabilities = calculate_poisson_probabilities(team_rate)
    opponent_probabilities = calculate_poisson_probabilities(opponent_rate)

    # League points of each scoreline, with the team goals as rows and the opponent goals as columns
    goals = np.arange(MAX_GOALS + 1)
    scoreline_points = np.where(
        goals[:, None] > goals[None, :],
        POINTS["WIN"],
        np.where(goals[:, None] == goals[None, :], POINTS["DRAW"], POINTS["LOSS"]),
    )

    # The derivative of the probability of k goals with respect to the rate is P(k - 1) - P(k)
    team_derivatives = -np.diff(team_probabilities, prepend=0.0)
    opponent_derivatives = -np.diff(opponent_probabilities, prepend=0.0)

    team_rate_derivative = team_derivatives @ scoreline_points @ opponent_probabilities
    opponent_rate_derivative = team_probabilities @ scoreline_points @ opponent_derivatives
    return float(team_rate_derivative), float(opponent_rate_derivative)


def calculate_match_contribution(
    metrics: dict,
    team: dict,
    opponent: dict,
    shot_effectiveness: float,
) -> float:
    """
    Calculate the match contribution of a player (subindex 1), before rescaling.

    Each action of the player is worth the change in the expected league points of their team when that action
    increases by one. Crosses, dribbles and passes increase the expected shots of the team, while interceptions,
    clearances, cards and tackles change the expected shots of the opponent. Expected shots become expected goals
    through the shot effectiveness.

    Args:
        metrics: Actions of the player.
        team: Actions of the player's team.
        opponent: Actions of the opponent.
        shot_effectiveness: Probability of scoring a goal with a shot.

    Returns:
        The match contribution of the player.
    """
    team_rate = shot_effectiveness * calculate_expected_shots(team, opponent)
    opponent_rate = shot_effectiveness * calculate_expected_shots(opponent, team)
    team_rate_derivative, opponent_rate_derivative = calculate_expected_points_derivatives(team_rate, opponent_rate)

    # Change in expected points for one extra shot of the team, and for one extra shot of the opponent
    team_shot_value = team_rate_derivative * shot_effectiveness
    opponent_shot_value = opponent_rate_derivative * shot_effectiveness

    contribution = team_shot_value * sum(
        MODEL_COEFFICIENTS[coefficient] * metrics[action] for action, coefficient in OWN_SHOT_RATE_ACTIONS.items()
    )
    contribution += opponent_shot_value * sum(
        MODEL_COEFFICIENTS[coefficient] * metrics[action] for action, coefficient in OPPONENT_SHOT_RATE_ACTIONS.items()
    )

    # The team tackle win ratio (won / lost) increases by 1 / lost for each tackle won,
    # and decreases by won / lost^2 for each tackle lost
    team_tackles_lost = max(team["tackles_lost"], 1)
    tackle_ratio_change = (
        metrics["tackles_won"] / team_tackles_lost - metrics["tackles_lost"] * team["tackles_won"] / team_tackles_lost**2
    )
    contribution += opponent_shot_value * MODEL_COEFFICIENTS["opp_tackle_win_ratio"] * tackle_ratio_change

    return contribution


def get_match_points(team_goals: int, opponent_goals: int) -> int:
    """Return the league points of a team given the match score."""
    if team_goals > opponent_goals:
        return POINTS["WIN"]
    if team_goals == opponent_goals:
        return POINTS["DRAW"]
    return POINTS["LOSS"]


def extract_player_metrics(
    dataset: EventDataset,
    players_info_df: pd.DataFrame,
) -> dict[str, dict[str, str | int]]:
    """
    Extract player metrics: minutes played, goals, assists and the actions of the shot rate model.

    Args:
        dataset: The event dataset containing player data.
        players_info_df: DataFrame containing player information.

    Returns:
        A dictionary mapping player names to their metrics.
    """
    player_metrics = {}

    # Get player position mapping
    players_position_dict = match_data.get_players_position_group(dataset)

    # Get unique teams to identify opponent team
    teams = players_info_df["team_name"].unique()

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
        opponent_team = teams[teams != player_team].item()

        # Get player metrics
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

        player_metrics[player_name] = {
            "nickname": player_nickname,
            "team": player_team,
            "opponent_team": opponent_team,
            "position": players_position_dict[player_name],
            "minutes_played": player_minutes,
            "goals": goals,
            "assists": assists,
            **count_action_metrics(player_dataset),
        }

    return player_metrics


def extract_team_metrics(
    dataset: EventDataset,
    team_minutes_dict: dict[str, int],
) -> dict[str, dict[str, str | int | float]]:
    """
    Extract team metrics: total minutes, goals, shots, goals from shots, the actions of the shot rate model and
    the tackle win ratio.

    Args:
        dataset: EventDataset containing the match data.
        team_minutes_dict: Dictionary mapping team names to total minutes played.

    Returns:
        A dictionary mapping team names to their metrics.
    """
    team_metrics = {}
    teams_goals = event_metrics.get_teams_goals(dataset)

    for team in dataset.metadata.teams:
        # Get specific team event data
        team_name = team.name
        team_dataset = dataset.filter(
            lambda event, team_name=team_name: (
                False if not hasattr(event.player, "name") else event.player.team.name == team_name
            )
        )

        # Get team metrics
        action_metrics = count_action_metrics(team_dataset)

        team_metrics[team_name] = {
            "total_minutes": team_minutes_dict[team_name],
            "goals": teams_goals[team_name],
            "shots": event_metrics.calculate_metric_for_player_dataset(team_dataset, EventType.SHOT),
            "shot_goals": event_metrics.calculate_metric_for_player_dataset(team_dataset, EventType.SHOT, ShotResult.GOAL),
            **action_metrics,
            "tackle_win_ratio": calculate_tackle_win_ratio(action_metrics["tackles_won"], action_metrics["tackles_lost"]),
        }

    return team_metrics


def calculate_players_performance_index(
    player_metrics: dict[str, dict],
    team_metrics: dict[str, dict],
    index_1_scale: float,
) -> pd.DataFrame:
    """
    Calculate the Player Performance Index (PPI) for each player based on their metrics and team metrics.

    Args:
        player_metrics: A dictionary mapping player names to their metrics, including their match contribution.
        team_metrics: A dictionary mapping team names to their metrics.
        index_1_scale: Factor that rescales the match contributions of the tournament to its league points.

    Returns:
        DataFrame containing PPI scores for each player.
    """
    ppi_list = []

    for player, metrics in player_metrics.items():
        # Extract metrics
        player_team, opponent_team = metrics["team"], metrics["opponent_team"]
        team_goals, opponent_goals = team_metrics[player_team]["goals"], team_metrics[opponent_team]["goals"]

        # Calculate minutes ratio once
        minutes_ratio = round(metrics["minutes_played"] / team_metrics[player_team]["total_minutes"], 2)

        # Subindex 1: Modelling Match Outcome
        index_1 = metrics["match_contribution"] * index_1_scale

        # Subindex 2: Points-Sharing Index
        index_2 = minutes_ratio * get_match_points(team_goals, opponent_goals)

        # Subindex 3: Appearance Index
        index_3 = minutes_ratio * POINTS["PER_GAME"]

        # Subindex 4: Goal-Scoring Index
        index_4 = metrics["goals"] * POINTS["PER_GOAL"]

        # Subindex 5: Assists Index
        index_5 = metrics["assists"] * POINTS["PER_ASSIST"]

        # Subindex 6: Clean-Sheets Index
        index_6 = CLEAN_SHEET_POINTS.get(metrics["position"], 0) if opponent_goals == 0 else 0

        # Final PPI calculation
        player_index = round(
            100
            * (
                INDEX_WEIGHTS["I1"] * index_1
                + INDEX_WEIGHTS["I2"] * index_2
                + INDEX_WEIGHTS["I3"] * index_3
                + INDEX_WEIGHTS["I4"] * index_4
                + INDEX_WEIGHTS["I5"] * index_5
                + INDEX_WEIGHTS["I6"] * index_6
            )
        )

        ppi_list.append(
            {
                "player": player,
                "nickname": metrics["nickname"],
                "team": metrics["team"],
                "position": metrics["position"],
                "index_score": player_index,
                "index_1": round(index_1, 4),
                "minutes_played": metrics["minutes_played"],
                "goals": metrics["goals"],
                "assists": metrics["assists"],
                **{column: metrics[column] for column in PLAYER_ACTION_COLUMNS},
            }
        )

    # Create DataFrame and rank players by index score
    ppi_df = pd.DataFrame(ppi_list)
    ranked_ppi_df = ppi_df.sort_values("index_score", ascending=False).reset_index(drop=True)
    ranked_ppi_df.insert(0, "rank", range(1, len(ranked_ppi_df) + 1))

    return ranked_ppi_df


def get_match_metrics(match_id: int) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Obtain the player and team metrics of a given match.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        The player metrics and the team metrics of the match.
    """
    # Load players info and team minutes
    players_info_df = match_data.get_players_info(match_id)
    team_minutes_dict = players_info_df.groupby("team_name")["minutes_played"].sum().to_dict()  # type: ignore

    # Load match data
    dataset = match_data.load_match_data(match_id)

    # Extract metrics
    player_metrics = extract_player_metrics(dataset, players_info_df)
    team_metrics = extract_team_metrics(dataset, team_minutes_dict)  # type: ignore

    return player_metrics, team_metrics


def get_tournament_ppi_scores(tournament: dict) -> pd.DataFrame:
    """
    Obtain PPI scores for all players in a given tournament.

    The match contributions (subindex 1) need two tournament values: the shot effectiveness, which is the share of
    shots that end in a goal, and the rescaling factor, which makes the contributions of all players add up to the
    league points won in the tournament.

    Args:
        tournament: A dictionary containing competition and season IDs.

    Returns:
        DataFrame containing PPI scores for each player in the tournament.
    """
    # Get the metrics of all matches in the tournament
    match_ids = tournaments.get_all_match_ids(tournament)
    matches_metrics = {
        match_id: get_match_metrics(match_id)
        for match_id in tqdm(match_ids, desc=f"Calculating PPI for matches in {tournament['label']}", ncols=150)
    }

    # Shot effectiveness of the tournament, held constant across teams and matches
    all_team_metrics = [team for _, team_metrics in matches_metrics.values() for team in team_metrics.values()]
    shot_effectiveness = sum(team["shot_goals"] for team in all_team_metrics) / sum(
        team["shots"] for team in all_team_metrics
    )

    # Match contributions of each player, before rescaling
    total_contribution = 0.0
    total_league_points = 0
    for player_metrics, team_metrics in matches_metrics.values():
        for metrics in player_metrics.values():
            metrics["match_contribution"] = calculate_match_contribution(
                metrics,
                team_metrics[metrics["team"]],
                team_metrics[metrics["opponent_team"]],
                shot_effectiveness,
            )
            total_contribution += metrics["match_contribution"]

        team_goals = [team["goals"] for team in team_metrics.values()]
        total_league_points += get_match_points(team_goals[0], team_goals[1]) + get_match_points(
            team_goals[1], team_goals[0]
        )

    index_1_scale = total_league_points / total_contribution

    # Calculate PPI for each match and concatenate results
    match_ppi_dfs = []
    for match_id, (player_metrics, team_metrics) in matches_metrics.items():
        match_ppi_df = calculate_players_performance_index(player_metrics, team_metrics, index_1_scale)

        # Save match PPI scores to CSV
        match_filename = paths.EA_SPORTS_PPI_OUTPUT_DIR / tournament["label"] / f"match_{match_id}_ppi_scores.csv"
        match_ppi_df.to_csv(match_filename, index=False)
        match_ppi_dfs.append(match_ppi_df)

    all_matches_ppi_df = pd.concat(match_ppi_dfs, ignore_index=True)

    # Aggregate PPI scores for players across all matches in the tournament
    tournament_ppi_df = (
        all_matches_ppi_df.groupby(
            ["player", "nickname", "team"],
            as_index=False,
        )
        .agg(
            {
                "position": lambda x: x.mode().loc[0],
                "index_score": "sum",
                "index_1": "sum",
                "minutes_played": "sum",
                "goals": "sum",
                "assists": "sum",
                **{column: "sum" for column in PLAYER_ACTION_COLUMNS},
            }
        )
        .sort_values("index_score", ascending=False)
        .reset_index(drop=True)
    )

    # Add rank column
    tournament_ppi_df.insert(0, "rank", range(1, len(tournament_ppi_df) + 1))

    # Add matches played column
    player_team_counts = all_matches_ppi_df.value_counts(["player", "nickname", "team"]).reset_index(name="matches_played")
    tournament_ppi_df = pd.merge(tournament_ppi_df, player_team_counts, how="left", on=["player", "nickname", "team"])

    # Save tournament PPI scores to CSV
    tournament_filename = paths.EA_SPORTS_PPI_OUTPUT_DIR / f"{tournament['label']}_ppi_scores.csv"
    tournament_ppi_df.to_csv(tournament_filename, index=False)

    return tournament_ppi_df


def main():
    # Calculate PPI for National Team Tournaments
    for tournament in tqdm(
        tournaments.NATIONAL_TEAM_TOURNAMENTS,
        desc="Processing National Team Tournaments",
        ncols=150,
    ):
        get_tournament_ppi_scores(tournament)

    # Calculate PPI for European Club Leagues
    for tournament in tqdm(
        tournaments.EUROPEAN_CLUB_LEAGUES,
        desc="Processing European Club Leagues",
        ncols=150,
    ):
        get_tournament_ppi_scores(tournament)


if __name__ == "__main__":
    main()
