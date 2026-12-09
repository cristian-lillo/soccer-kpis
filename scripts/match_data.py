"""Loading of StatsBomb match data and player information shared by the models."""

import warnings

import pandas as pd
from kloppy import statsbomb
from kloppy.domain import CardType, EventDataset, Time
from socceraction.data.statsbomb import StatsBombLoader

from config import paths

# Warning raised by the socceraction StatsBomb loader
warnings.filterwarnings(
    "ignore",
    message="Downcasting object dtype arrays on .fillna, .ffill, .bfill is deprecated and will change in a future version.",
    category=FutureWarning,
)


def get_players_info(match_id: int) -> pd.DataFrame:
    """
    Retrieve player information for a given match.

    Args:
        match_id (int): StatsBomb match ID.

    Returns:
        DataFrame containing player names, nicknames, team names, and minutes played.
    """
    SBL = StatsBombLoader(getter="local", root=str(paths.STATSBOMB_DIR))

    players_df = SBL.players(game_id=match_id)
    teams_df = SBL.teams(game_id=match_id)

    merged_df = players_df.merge(teams_df, on="team_id", how="left")

    # Use the full name when the player has no nickname
    has_nickname = merged_df["nickname"].notna() & (merged_df["nickname"].astype(str) != "")
    merged_df["nickname"] = merged_df["nickname"].where(has_nickname, merged_df["player_name"])

    return merged_df[["player_name", "nickname", "team_name", "minutes_played"]]


def load_match_data(match_id: int) -> EventDataset:
    """
    Load the event dataset of a given match, without the penalty shootout.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        The EventDataset of the match.
    """
    dataset = statsbomb.load(
        event_data=paths.STATSBOMB_EVENTS_DIR / f"{match_id}.json",
        lineup_data=paths.STATSBOMB_LINEUPS_DIR / f"{match_id}.json",
    )

    # Filter out events from penalty shootouts
    return dataset.filter(lambda event: event.period.id != 5)


def get_players_position_group(dataset: EventDataset) -> dict[str, str]:
    """
    Determine the main position group of all players based on time spent in each position.

    Args:
        dataset: The event dataset containing player position data.

    Returns:
        The main position group of each player as a dictionary.
    """
    player_positions = {}

    for team in dataset.metadata.teams:
        for player in team.players:
            player_position = ("Unknown", 0)

            for start_time, end_time, position in player.positions.ranges():
                position_duration = (end_time - start_time).total_seconds()
                position_group = position.position_group.name

                # Compare and update the variable if this position has longer duration
                prev_position, prev_duration = player_position
                if position_group != prev_position and position_duration > prev_duration:
                    player_position = (position_group, position_duration)

            player_positions[player.name] = player_position[0]

    return player_positions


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
