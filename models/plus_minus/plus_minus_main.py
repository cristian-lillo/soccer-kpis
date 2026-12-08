"""
Module to calculate offensive and defensive plus-minus scores for a match.
"""

import warnings
from datetime import timedelta

import pandas as pd
from kloppy.domain import CardType, EventDataset, Time
from tqdm import tqdm

from config import paths, players, tournaments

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


def convert_timedelta_to_minutes(duration: timedelta) -> int:
    """Convert a timedelta object to total minutes, rounding up if seconds are 30 or more."""
    minutes, seconds = divmod(duration.seconds, 60)
    return minutes + 1 if seconds >= 30 else minutes


def get_periods_duration(dataset: EventDataset) -> dict[str, int]:
    """ "Retrieve the duration of each period in a match, converting to total minutes."""
    periods = dataset.metadata.periods
    durations = {f"{period.id}": period.duration for period in periods}
    return {f"{key}": convert_timedelta_to_minutes(duration) for key, duration in durations.items()}


def convert_time_to_minutes(dataset: EventDataset, time: Time) -> int:
    """
    Convert a match time to minutes since kick-off, considering the duration of previous periods.

    Args:
        dataset: The event dataset for the match.
        time: The match time to convert.

    Returns:
        The total number of minutes represented by the match time.
    """
    periods_duration = get_periods_duration(dataset)

    current_period = int(time.period.id)
    previous_periods_minutes = sum(periods_duration.get(str(i), 0) for i in range(1, current_period))

    if current_period == 5:
        return previous_periods_minutes  # Don't add extra minutes for penalty shootouts
    else:
        return previous_periods_minutes + convert_timedelta_to_minutes(time.timestamp)


def get_sending_off_times(dataset: EventDataset) -> dict[str, Time]:
    """
    Get the time of each sending-off (red card or second yellow card) in a match.

    Args:
        dataset: The event dataset for the match.

    Returns:
        A dictionary mapping the names of sent-off players to the time of their sending-off.
    """
    sending_off_times = {}

    for event in dataset.find_all("card"):
        if event.card_type in [CardType.SECOND_YELLOW, CardType.RED] and event.player is not None:  # type: ignore
            sending_off_times[event.player.full_name] = event.time

    return sending_off_times


def get_player_on_pitch_times(
    dataset: EventDataset,
    player_name: str,
    sending_off_times: dict[str, Time],
) -> tuple[Time | None, Time | None]:
    """
    Determine the times when a player entered and left the pitch.

    Kloppy keeps the position of a sent-off player until the end of the match, so a red card (or second
    yellow card) ends the player's time on the pitch.

    Args:
        dataset: The event dataset containing player position data.
        player_name: The name of the player.
        sending_off_times: The time of each sending-off in the match.

    Returns:
        A tuple containing the start and end times of the player's participation.
    """
    player_start_time = None
    player_end_time = None

    # Iterate through dataset to find player's position history
    for team in dataset.metadata.teams:
        for player in team.players:
            # Only get position for the specified player
            if player.full_name == player_name:
                for start_time, end_time, _ in player.positions.ranges():
                    if player_start_time is None or start_time < player_start_time:
                        player_start_time = start_time
                    if player_end_time is None or end_time > player_end_time:
                        player_end_time = end_time

    # End the player's participation at the time of a sending-off
    sending_off_time = sending_off_times.get(player_name)
    if player_end_time is not None and sending_off_time is not None and sending_off_time < player_end_time:
        player_end_time = sending_off_time

    return player_start_time, player_end_time


def calculate_plus_minus_score(
    match_goals: list[tuple[Time, str]],
    player_start_time: Time | None,
    player_end_time: Time | None,
    team: str,
) -> float:
    """
    Calculate the plus-minus score for a player: goals scored minus goals conceded by the player's team
    while the player was on the pitch.

    Args:
        match_goals (list): The time and scoring team of each goal in the match.
        player_start_time (Time): The time when the player entered the pitch.
        player_end_time (Time): The time when the player left the pitch.
        team (str): The name of the player's team.

    Returns:
        float: The plus-minus score for the player.
    """
    plus_minus_score = 0.0

    if player_start_time is None or player_end_time is None:
        return plus_minus_score

    for goal_time, scoring_team in match_goals:
        # Kloppy times support "<" but not "<=": the player was on the pitch if start <= goal < end
        if not goal_time < player_start_time and goal_time < player_end_time:
            plus_minus_score += 1 if scoring_team == team else -1

    return plus_minus_score


def calculate_match_plus_minus_scores(
    dataset: EventDataset,
    match_goals: list[tuple[Time, str]],
    players_info_df: pd.DataFrame,
) -> pd.DataFrame:
    plus_minus_df = players_info_df.copy()
    sending_off_times = get_sending_off_times(dataset)

    for index, row in plus_minus_df.iterrows():
        player_start_time, player_end_time = get_player_on_pitch_times(dataset, row["player_name"], sending_off_times)

        plus_minus_df.at[index, "plus_minus_score"] = calculate_plus_minus_score(
            match_goals,
            player_start_time,
            player_end_time,
            row["team_name"],
        )
        plus_minus_df.at[index, "start_time"] = convert_time_to_minutes(dataset, player_start_time)  # type: ignore
        plus_minus_df.at[index, "end_time"] = convert_time_to_minutes(dataset, player_end_time)  # type: ignore

    plus_minus_df = plus_minus_df.sort_values(by="plus_minus_score", ascending=False).reset_index(drop=True)
    plus_minus_df.insert(0, "rank", range(1, len(plus_minus_df) + 1))
    plus_minus_df = plus_minus_df.astype({"start_time": int, "end_time": int})

    plus_minus_df.rename(columns={"player_name": "player", "team_name": "team"}, inplace=True)

    return plus_minus_df


def get_match_plus_minus_scores(match_id: int) -> pd.DataFrame:
    """
    Obtain Plus-Minus scores for all players in a given match.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        DataFrame containing Plus-Minus scores for each player in the match.
    """
    players_info_df = players.get_players_info(match_id)
    dataset, _ = players.load_match_data(match_id)

    match_goals = players.get_match_goals(dataset)

    plus_minus_df = calculate_match_plus_minus_scores(dataset, match_goals, players_info_df)

    return plus_minus_df


def get_tournament_plus_minus_scores(tournament: dict) -> pd.DataFrame:
    """
    Obtain Plus-Minus scores for all players in a given tournament.

    Args:
        tournament: A dictionary containing competition and season IDs.

    Returns:
        DataFrame containing Plus-Minus scores for each player in the tournament.
    """
    # Get all match IDs for the tournament
    match_ids = tournaments.get_all_match_ids(tournament)

    # Initialize empty DataFrame to store tournament Plus-Minus scores
    all_matches_plus_minus_df = pd.DataFrame(
        columns=[
            "rank",
            "player",
            "nickname",
            "team",
            "plus_minus_score",
            "minutes_played",
        ]
    )

    # Calculate Plus-Minus scores for each match and concatenate results
    for match_id in tqdm(
        match_ids,
        desc=f"Calculating Plus-Minus scores for matches in {tournament['label']}",
        ncols=150,
    ):
        match_plus_minus_df = get_match_plus_minus_scores(match_id)

        # Save match Plus-Minus scores to CSV
        match_filename = paths.PLUS_MINUS_OUTPUT_DIR / tournament["label"] / f"match_{match_id}_plus_minus_scores.csv"
        match_plus_minus_df.to_csv(match_filename, index=False)

        # Combine match Plus-Minus scores into all matches DataFrame
        if all_matches_plus_minus_df.empty:
            all_matches_plus_minus_df = match_plus_minus_df
        else:
            all_matches_plus_minus_df = pd.concat([all_matches_plus_minus_df, match_plus_minus_df], ignore_index=True)

    # Aggregate Plus-Minus scores for players across all matches in the tournament
    tournament_plus_minus_df = (
        all_matches_plus_minus_df.groupby(
            ["player", "nickname", "team"],
            as_index=False,
        )
        .agg(
            {
                "plus_minus_score": "sum",
                "minutes_played": "sum",
            }
        )
        .sort_values("plus_minus_score", ascending=False)
        .reset_index(drop=True)
    )

    # Add rank column
    tournament_plus_minus_df.insert(0, "rank", range(1, len(tournament_plus_minus_df) + 1))

    # Add matches played column
    player_team_counts = all_matches_plus_minus_df.value_counts(["player", "nickname", "team"]).reset_index(name="matches_played")
    tournament_plus_minus_df = pd.merge(tournament_plus_minus_df, player_team_counts, how="left", on=["player", "nickname", "team"])

    # Save tournament Plus-Minus scores to CSV
    tournament_filename = paths.PLUS_MINUS_OUTPUT_DIR / f"{tournament['label']}_plus_minus_scores.csv"
    tournament_plus_minus_df.to_csv(tournament_filename, index=False)

    return tournament_plus_minus_df


def main():
    # Calculate Plus-Minus for National Team Tournaments
    for tournament in tqdm(
        tournaments.NATIONAL_TEAM_TOURNAMENTS,
        desc="Processing National Team Tournaments",
        ncols=150,
    ):
        get_tournament_plus_minus_scores(tournament)

    # Calculate Plus-Minus for European Club Leagues
    for tournament in tqdm(
        tournaments.EUROPEAN_CLUB_LEAGUES,
        desc="Processing European Club Leagues",
        ncols=150,
    ):
        get_tournament_plus_minus_scores(tournament)


if __name__ == "__main__":
    main()
