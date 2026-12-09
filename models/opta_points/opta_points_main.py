"""
Opta Points Calculator

This script calculates Opta Points for soccer players based on their match performance metrics.
"""

import warnings
from datetime import timedelta

import pandas as pd
from kloppy.domain import (
    CardType,
    DuelResult,
    EventDataset,
    EventType,
    GoalkeeperActionType,
    GoalkeeperQualifier,
    PassResult,
    PassType,
    SetPieceQualifier,
    SetPieceType,
    ShotResult,
    Time,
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

# Define points for each action
ACTION_POINTS = {
    "goals": 1,
    "shots_on_target": 0.4,
    "shots_off_target": 0.2,
    "blocked_shots": 0.2,
    "own_goals": -0.5,
    "assists": 0.6,
    "passes": 0.02,
    "crosses": 0.02,
    "tackles": 0.2,
    "interceptions": 0.2,
    "fouls_won": 0.1,
    "fouls_conceded": -0.1,
    "offsides": -0.1,
    "yellow_cards": -0.2,
    "red_cards": -0.5,
    "goals_conceded_field_player": -0.1,
    "goals_conceded_goalkeeper": -0.6,
    "penalties_won": 0.4,
    "saves": 0.5,
    "penalties_saved": 0.5,
}

# Every player starts a match with a base rating, and match ratings are capped
BASE_RATING = 5.5
MIN_RATING = 3.0
MAX_RATING = 10.0


def categorize_players_by_position(dataset: EventDataset) -> dict[str, str]:
    """
    Categorize players into 'Goalkeeper' or 'Field Player' based on their positions.

    Args:
        dataset: The event dataset.

    Returns:
        A dictionary mapping player names to their position category.
    """
    player_position_dict = {}

    for team in dataset.metadata.teams:
        for player in team.players:
            for _, _, position in player.positions.ranges():
                if position.name == "Goalkeeper":  # Check if position is Goalkeeper
                    player_position_dict[player.name] = "Goalkeeper"
                    break
            if player.name not in player_position_dict:  # If not assigned as Goalkeeper, assign as Field Player
                player_position_dict[player.name] = "Field Player"

    return player_position_dict


def count_player_offsides(dataset: EventDataset) -> dict[str, int]:
    """
    Count offsides for each player.

    An offside pass is attributed to its receiver. StatsBomb "Offside" events, which are not passes, are
    counted for their player.

    Args:
        dataset: The event dataset.

    Returns:
        A dictionary mapping player names to their offsides count.
    """
    player_offsides = {}

    for event in dataset.events:
        if event.period.id == 5:
            continue

        # Offside pass: iterate through related events to find the receiver
        if event.event_type == EventType.PASS and event.result == PassResult.OFFSIDE:  # type: ignore
            for related_event_id in event.related_event_ids:  # type: ignore
                related_event = dataset.get_event_by_id(related_event_id)

                # Check if the related event is a GENERIC event (Ball Receipt)
                if related_event.event_type == EventType.GENERIC:  # type: ignore
                    receiver_name = related_event.player.name  # type: ignore
                    player_offsides[receiver_name] = player_offsides.get(receiver_name, 0) + 1

        # Offside not caused by a pass
        elif event.event_type == EventType.GENERIC and event.event_name == "Offside" and event.player:
            player_offsides[event.player.name] = player_offsides.get(event.player.name, 0) + 1

    return player_offsides


def count_goals_conceded_on_pitch(
    match_goals: list[tuple[Time, str]],
    player_start_time: Time | None,
    player_end_time: Time | None,
    team: str,
) -> int:
    """
    Count the goals conceded by a player's team while the player was on the pitch, including own goals.

    Args:
        match_goals: The time and scoring team of each goal in the match.
        player_start_time: The time when the player entered the pitch.
        player_end_time: The time when the player left the pitch.
        team: The name of the player's team.

    Returns:
        The number of goals conceded while the player was on the pitch.
    """
    if player_start_time is None or player_end_time is None:
        return 0

    # Kloppy times support "<" but not "<=": the player was on the pitch if start <= goal < end
    return sum(
        1
        for goal_time, scoring_team in match_goals
        if scoring_team != team and not goal_time < player_start_time and goal_time < player_end_time
    )


def count_penalties_won(dataset: EventDataset) -> dict[str, int]:
    """
    Count penalties won for each player.

    Kloppy does not keep the StatsBomb flag that marks a won foul as a penalty (`foul_won.penalty`), so the
    penalty is assigned to the player of the "Foul Won" event recorded at the same time as the last foul
    committed before each penalty shot. Penalties without a won foul, such as handballs, are not assigned.

    Args:
        dataset: The event dataset.

    Returns:
        A dictionary mapping player names to their penalties won count.
    """
    penalties_won = {}

    for event in dataset.events:
        is_penalty_shot = (
            event.event_type == EventType.SHOT
            and event.period.id != 5
            and event.get_qualifier_value(SetPieceQualifier) == SetPieceType.PENALTY  # type: ignore
        )
        if not is_penalty_shot:
            continue

        # Look for the foul committed that caused the penalty, stopping at the previous shot
        foul_committed = event.prev_record
        while foul_committed is not None and foul_committed.event_type not in [
            EventType.FOUL_COMMITTED,
            EventType.SHOT,
        ]:
            foul_committed = foul_committed.prev_record

        if foul_committed is None or foul_committed.event_type != EventType.FOUL_COMMITTED:
            continue

        # The foul won is recorded at the same time as the foul committed (up to a few milliseconds apart),
        # usually after its card
        same_time_events = []
        for direction in ["prev_record", "next_record"]:
            neighbour = getattr(foul_committed, direction)
            while (
                neighbour is not None
                and neighbour.period == foul_committed.period
                and abs(neighbour.timestamp - foul_committed.timestamp) <= timedelta(seconds=1)
            ):
                same_time_events.append(neighbour)
                neighbour = getattr(neighbour, direction)

        for foul_won in same_time_events:
            if foul_won.event_type == EventType.GENERIC and foul_won.event_name == "Foul Won":
                player_name = foul_won.player.name  # type: ignore
                penalties_won[player_name] = penalties_won.get(player_name, 0) + 1
                break

    return penalties_won


def count_penalties_saved(dataset: EventDataset) -> tuple[dict[str, int], dict[str, int]]:
    """
    Count penalties saved for each goalkeeper.

    Kloppy loads the StatsBomb "Penalty Saved" goalkeeper event as a generic event without qualifiers, so
    each saved penalty shot is assigned to the first player of the opposing team recorded at the same time
    as the shot, who is the goalkeeper. Since a penalty save is also a save, the penalties saved whose
    goalkeeper event is not marked as a save are counted apart, to add them to the saves.

    Args:
        dataset: The event dataset.

    Returns:
        Two dictionaries mapping goalkeeper names to their penalties saved, and to the penalties saved that
        are not marked as saves.
    """
    penalties_saved = {}
    unmarked_penalty_saves = {}

    for event in dataset.events:
        is_saved_penalty_shot = (
            event.event_type == EventType.SHOT
            and event.period.id != 5
            and event.get_qualifier_value(SetPieceQualifier) == SetPieceType.PENALTY  # type: ignore
            and event.result == ShotResult.SAVED  # type: ignore
        )
        if not is_saved_penalty_shot:
            continue

        # The goalkeeper event is recorded at the same time as the shot (up to a few milliseconds apart)
        for direction in ["next_record", "prev_record"]:
            neighbour = getattr(event, direction)
            goalkeeper = None
            while (
                neighbour is not None
                and neighbour.period == event.period
                and abs(neighbour.timestamp - event.timestamp) <= timedelta(seconds=1)
            ):
                if neighbour.team != event.team and neighbour.player is not None:
                    goalkeeper = neighbour.player
                    break
                neighbour = getattr(neighbour, direction)
            if goalkeeper is not None:
                penalties_saved[goalkeeper.name] = penalties_saved.get(goalkeeper.name, 0) + 1
                is_marked_save = neighbour.event_type == EventType.GOALKEEPER and (
                    GoalkeeperActionType.SAVE in neighbour.get_qualifier_values(GoalkeeperQualifier)
                )
                if not is_marked_save:
                    unmarked_penalty_saves[goalkeeper.name] = unmarked_penalty_saves.get(goalkeeper.name, 0) + 1
                break

    return penalties_saved, unmarked_penalty_saves


def extract_player_metrics(
    dataset: EventDataset,
    players_info_df: pd.DataFrame,
    player_positions_dict: dict[str, str],
) -> dict[str, dict[str, str | int]]:
    """
    Extract performance metrics for each player.

    Args:
        dataset: The event dataset.
        players_info_df: DataFrame containing player information.
        player_positions_dict: A dictionary mapping player names to their position category.

    Returns:
        A dictionary mapping player names to their performance metrics.
    """
    player_metrics = {}

    # Execute helper functions
    offsides_mapping = count_player_offsides(dataset)
    match_goals = event_metrics.get_match_goals(dataset)
    sending_off_times = match_data.get_sending_off_times(dataset)
    penalties_won_mapping = count_penalties_won(dataset)
    penalties_saved_mapping, unmarked_penalty_saves_mapping = count_penalties_saved(dataset)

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

        # Goals (G)
        goals = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            ShotResult.GOAL,
        )

        # Shots on target (SonT)
        shots_on_target = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            [ShotResult.GOAL, ShotResult.SAVED],
        )

        # Shots off target (SoffT)
        shots_off_target = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            [ShotResult.OFF_TARGET, ShotResult.POST],
        )

        # Blocked shots (BS)
        blocked_shots = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            ShotResult.BLOCKED,
        )

        # Own goals (OG)
        own_goals = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.SHOT,
            ShotResult.OWN_GOAL,
        )

        # Assists (A)
        assists = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.ASSIST,
        )

        # Passes (P)
        passes = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            qualifier_filter=[PassType.CROSS, PassType.HAND_PASS, SetPieceType.THROW_IN],
            exclude_qualifier=True,
        )

        # Crosses (C)
        crosses = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.PASS,
            PassResult.COMPLETE,
            PassType.CROSS,
        )

        # Tackles (Tk)
        tackles = event_metrics.calculate_tackles_for_dataset(player_dataset, DuelResult.WON)

        # Interceptions (INT)
        # Opta counts an interception whatever happens to the ball afterwards
        interceptions = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.INTERCEPTION,
        )

        # Fouls won (FW)
        fouls_won = event_metrics.calculate_generic_metric_for_dataset(player_dataset, event_name="Foul Won")

        # Fouls conceded (FC)
        fouls_conceded = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.FOUL_COMMITTED,
        )

        # Offsides (O)
        offsides = offsides_mapping.get(player_name, 0)

        # Yellow cards (YC)
        yellow_cards = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.CARD,
            card_filter=CardType.FIRST_YELLOW,
        )

        # Red cards (RC)
        red_cards = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.CARD,
            card_filter=[CardType.SECOND_YELLOW, CardType.RED],
        )

        # Goals conceded (GC)
        # Only the goals conceded while the player was on the pitch count
        player_start_time, player_end_time = match_data.get_player_on_pitch_times(dataset, player_name, sending_off_times)
        goals_conceded = count_goals_conceded_on_pitch(match_goals, player_start_time, player_end_time, str(player_team))

        # Penalties won (PW)
        # This is a subset of Fouls won (FW)
        penalties_won = penalties_won_mapping.get(player_name, 0)

        # Saves (SAV)
        # A penalty save is also a save, but Kloppy does not mark every penalty save as one
        saves = event_metrics.calculate_metric_for_player_dataset(
            player_dataset,
            EventType.GOALKEEPER,
            qualifier_filter=GoalkeeperActionType.SAVE,
        ) + unmarked_penalty_saves_mapping.get(player_name, 0)

        # Penalties saved (PS)
        # This is a subset of Saves (SAV)
        penalties_saved = penalties_saved_mapping.get(player_name, 0)

        player_metrics[player_name] = {
            "nickname": player_nickname,
            "team": player_team,
            "position": player_positions_dict[player_name],
            "minutes_played": player_minutes,
            "goals": goals,
            "shots_on_target": shots_on_target,
            "shots_off_target": shots_off_target,
            "blocked_shots": blocked_shots,
            "own_goals": own_goals,
            "assists": assists,
            "passes": passes,
            "crosses": crosses,
            "tackles": tackles,
            "interceptions": interceptions,
            "fouls_won": fouls_won,
            "fouls_conceded": fouls_conceded,
            "offsides": offsides,
            "yellow_cards": yellow_cards,
            "red_cards": red_cards,
            "goals_conceded": goals_conceded,
            "penalties_won": penalties_won,
            "saves": saves,
            "penalties_saved": penalties_saved,
        }

    return player_metrics


def calculate_opta_points_for_players(player_metrics: dict) -> pd.DataFrame:
    """
    Calculate Opta Points for each player.

    Args:
        player_metrics: A dictionary containing player metrics.

    Returns:
        A DataFrame containing Opta Points for each player.
    """

    # Initialize list to hold player Opta Points
    opta_points_list = []

    for player, metrics in player_metrics.items():
        player_points = BASE_RATING

        # Multiply each metric by its corresponding point value
        for metric, value in metrics.items():
            if metric in ACTION_POINTS:
                if metric == "goals_conceded":
                    if metrics["position"] == "Goalkeeper":
                        player_points += ACTION_POINTS["goals_conceded_goalkeeper"] * value
                    else:
                        player_points += ACTION_POINTS["goals_conceded_field_player"] * value
                else:
                    player_points += ACTION_POINTS[metric] * value

        # Match ratings are capped between the lowest and highest possible ratings
        player_points = min(max(player_points, MIN_RATING), MAX_RATING)

        # Append player Opta Points data to list
        opta_points_list.append(
            {
                "player": player,
                "nickname": metrics["nickname"],
                "team": metrics["team"],
                "position": metrics["position"],
                "opta_points": player_points,
                "minutes_played": metrics["minutes_played"],
                "goals": metrics["goals"],
                "shots_on_target": metrics["shots_on_target"],
                "shots_off_target": metrics["shots_off_target"],
                "blocked_shots": metrics["blocked_shots"],
                "own_goals": metrics["own_goals"],
                "assists": metrics["assists"],
                "passes": metrics["passes"],
                "crosses": metrics["crosses"],
                "tackles": metrics["tackles"],
                "interceptions": metrics["interceptions"],
                "fouls_won": metrics["fouls_won"],
                "fouls_conceded": metrics["fouls_conceded"],
                "offsides": metrics["offsides"],
                "yellow_cards": metrics["yellow_cards"],
                "red_cards": metrics["red_cards"],
                "goals_conceded": metrics["goals_conceded"],
                "penalties_won": metrics["penalties_won"],
                "saves": metrics["saves"],
                "penalties_saved": metrics["penalties_saved"],
            }
        )

    # Create DataFrame and rank players by Opta Points
    opta_points_df = pd.DataFrame(opta_points_list)
    ranked_opta_points_df = opta_points_df.sort_values("opta_points", ascending=False).reset_index(drop=True)
    ranked_opta_points_df.insert(0, "rank", range(1, len(ranked_opta_points_df) + 1))

    return ranked_opta_points_df


def get_match_opta_points(match_id: int) -> pd.DataFrame:
    """
    Obtain Opta Points for all players in a given match.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        DataFrame containing Opta Points for each player in the match.
    """
    # Load players info and match data
    players_info_df = match_data.get_players_info(match_id)
    dataset = match_data.load_match_data(match_id)

    # Get player positions
    player_positions_dict = categorize_players_by_position(dataset)

    # Extract player metrics
    player_metrics = extract_player_metrics(dataset, players_info_df, player_positions_dict)

    # Calculate Opta Points for players
    opta_points_df = calculate_opta_points_for_players(player_metrics)

    return opta_points_df


def get_tournament_opta_points(tournament: dict) -> pd.DataFrame:
    """
    Obtain Opta Points for all players in a given tournament.

    Args:
        tournament: A dictionary containing competition and season IDs.

    Returns:
        DataFrame containing Opta Points for each player in the tournament.
    """
    # Get all match IDs for the tournament
    match_ids = tournaments.get_all_match_ids(tournament)

    # Initialize empty DataFrame to store tournament Opta Points scores
    all_matches_opta_points_df = pd.DataFrame(
        columns=[
            "rank",
            "player",
            "nickname",
            "team",
            "position",
            "opta_points",
            "minutes_played",
            "goals",
            "shots_on_target",
            "shots_off_target",
            "blocked_shots",
            "own_goals",
            "assists",
            "passes",
            "crosses",
            "tackles",
            "interceptions",
            "fouls_won",
            "fouls_conceded",
            "offsides",
            "yellow_cards",
            "red_cards",
            "goals_conceded",
            "penalties_won",
            "saves",
            "penalties_saved",
        ]
    )

    # Calculate Opta Points for each match and concatenate results
    for match_id in tqdm(match_ids, desc=f"Calculating Opta Points for matches in {tournament['label']}", ncols=150):
        match_opta_points_df = get_match_opta_points(match_id)

        # Save match Opta Points to CSV
        match_filename = paths.OPTA_POINTS_OUTPUT_DIR / tournament["label"] / f"match_{match_id}_opta_points.csv"
        match_opta_points_df.to_csv(match_filename, index=False)

        # Combine match Opta Points into all matches DataFrame
        if all_matches_opta_points_df.empty:
            all_matches_opta_points_df = match_opta_points_df
        else:
            all_matches_opta_points_df = pd.concat(
                [all_matches_opta_points_df, match_opta_points_df],
                ignore_index=True,
            )

    # Aggregate Opta Points for players across all matches in the tournament
    tournament_opta_points_df = (
        all_matches_opta_points_df.groupby(
            ["player", "nickname", "team"],
            as_index=False,
        )
        .agg(
            {
                "position": lambda x: x.mode().loc[0],
                "opta_points": "sum",
                "minutes_played": "sum",
                "goals": "sum",
                "shots_on_target": "sum",
                "shots_off_target": "sum",
                "blocked_shots": "sum",
                "own_goals": "sum",
                "assists": "sum",
                "passes": "sum",
                "crosses": "sum",
                "tackles": "sum",
                "interceptions": "sum",
                "fouls_won": "sum",
                "fouls_conceded": "sum",
                "offsides": "sum",
                "yellow_cards": "sum",
                "red_cards": "sum",
                "goals_conceded": "sum",
                "penalties_won": "sum",
                "saves": "sum",
                "penalties_saved": "sum",
            }
        )
        .sort_values("opta_points", ascending=False)
        .reset_index(drop=True)
    )

    # Add rank column
    tournament_opta_points_df.insert(0, "rank", range(1, len(tournament_opta_points_df) + 1))

    # Add matches played column
    player_team_counts = all_matches_opta_points_df.value_counts(["player", "nickname", "team"]).reset_index(name="matches_played")
    tournament_opta_points_df = pd.merge(
        tournament_opta_points_df, player_team_counts, how="left", on=["player", "nickname", "team"]
    )

    # Save tournament Opta Points to CSV
    tournament_filename = paths.OPTA_POINTS_OUTPUT_DIR / f"{tournament['label']}_opta_points.csv"
    tournament_opta_points_df.to_csv(tournament_filename, index=False)

    return tournament_opta_points_df


def main():
    # Calculate Opta Points for National Team Tournaments
    for tournament in tqdm(
        tournaments.NATIONAL_TEAM_TOURNAMENTS,
        desc="Processing National Team Tournaments",
        ncols=150,
    ):
        get_tournament_opta_points(tournament)

    # Calculate Opta Points for European Club Leagues
    for tournament in tqdm(
        tournaments.EUROPEAN_CLUB_LEAGUES,
        desc="Processing European Club Leagues",
        ncols=150,
    ):
        get_tournament_opta_points(tournament)


if __name__ == "__main__":
    main()
