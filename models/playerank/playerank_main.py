"""
PlayeRank (Pappalardo et al., 2019)

The StatsBomb events of each player are mapped to the Wyscout features used by PlayeRank, in the same way the
authors' code builds them: each event belongs to a single Wyscout event type and adds one feature per tag (for
example, an accurate pass that leads to a shot adds both "Pass-Simple pass-accurate" and "Pass-Simple pass-key
pass"). The performance score is the weighted sum of these features, and the rating adds the goals scored.

The feature weights are learned from the Wyscout data of the authors, as in their tutorial, with the match outcome
as target.
"""

import json
from collections import Counter, defaultdict

import pandas as pd
from kloppy.domain import (
    CardQualifier,
    CardType,
    CounterAttackQualifier,
    DuelQualifier,
    DuelResult,
    DuelType,
    Event,
    EventDataset,
    EventType,
    PassQualifier,
    PassResult,
    PassType,
    SetPieceQualifier,
    SetPieceType,
    ShotResult,
    TakeOnResult,
)
from tqdm import tqdm

from config import paths, tournaments
from scripts import match_data

FEATURE_WEIGHTS_FILEPATH = paths.PLAYERANK_DIR / "feature_weights.json"

# Weight of the goals scored in the player rating, as in the authors' tutorial
ALPHA_GOALS = 0.1

# Wyscout marks a shot as accurate when it is on target
SHOT_ON_TARGET = [ShotResult.GOAL, ShotResult.SAVED]

# Wyscout gives each open-play pass a single type, so the StatsBomb pass types are taken in this order of
# precedence, from the most specific intention of the pass to its trajectory. Passes without any of them are
# simple passes
PASS_TYPE_HIERARCHY = [
    (PassType.HAND_PASS, "Hand pass"),
    (PassType.CROSS, "Cross"),
    (PassType.HEAD_PASS, "Head pass"),
    (PassType.THROUGH_BALL, "Smart pass"),
    (PassType.SMART_PASS, "Smart pass"),
    (PassType.HIGH_PASS, "High pass"),
    (PassType.LAUNCH, "Launch"),
]

# A foul with a card adds only the feature of its card
FOUL_CARD_FEATURES = {
    CardType.FIRST_YELLOW: "Foul-yellow card",
    CardType.SECOND_YELLOW: "Foul-second yellow card",
    CardType.RED: "Foul-red card",
}


def train() -> None:
    """
    Learn the feature weights from the authors' Wyscout data, following their tutorial.

    Each example is the difference between the features of a team and those of its opponent in a match, and its
    label is the match outcome: positive when the team wins (goal difference above zero) and negative otherwise,
    as in the paper. The goals are only used for the label, not as a feature.
    """
    from models.playerank.pappalardo.playerank.features import (
        goalScoredFeatures,
        qualityFeatures,
        relativeAggregation,
    )
    from models.playerank.pappalardo.playerank.models import Weighter

    quality = qualityFeatures.qualityFeatures().createFeature(
        events_path=str(paths.WYSCOUT_PAPPALARDO_DIR / "events" / "*.json"),
        players_file=str(paths.WYSCOUT_PAPPALARDO_DIR / "players.json"),
        entity="team",
    )
    goals = goalScoredFeatures.goalScoredFeatures().createFeature(
        matches_path=str(paths.WYSCOUT_PAPPALARDO_DIR / "matches" / "*.json"),
    )

    aggregation = relativeAggregation.relativeAggregation()
    aggregation.set_features([quality, goals])
    df = aggregation.aggregate(to_dataframe=True)

    weighter = Weighter.Weighter(label_type="w-dl")
    weighter.fit(df, target="goal-scored", var_threshold=0.02, filename=str(FEATURE_WEIGHTS_FILEPATH))


def load_feature_weights() -> dict[str, float]:
    """Load the weight of each Wyscout feature."""
    with open(FEATURE_WEIGHTS_FILEPATH, encoding="utf-8") as file:
        return json.load(file)


def get_pass_features(event: Event) -> list[str]:
    """Map a StatsBomb pass to its Wyscout features."""
    if event.result is None:
        return []

    accuracy = "accurate" if event.result == PassResult.COMPLETE else "not accurate"
    set_piece = event.get_qualifier_value(SetPieceQualifier)
    pass_types = event.get_qualifier_values(PassQualifier)

    # Set-piece passes are Wyscout free-kick events, whose only tags are accurate and not accurate
    if set_piece == SetPieceType.CORNER_KICK:
        return [f"Free Kick-Corner-{accuracy}"]
    if set_piece == SetPieceType.THROW_IN:
        return [f"Free Kick-Throw in-{accuracy}"]
    if set_piece == SetPieceType.GOAL_KICK:
        # Wyscout goal kicks have no accuracy tag
        return ["Free Kick-Goal kick"]
    if set_piece == SetPieceType.FREE_KICK:
        subevent = "Free kick cross" if PassType.CROSS in pass_types else "Free Kick"
        return [f"Free Kick-{subevent}-{accuracy}"]

    subevent = next((name for pass_type, name in PASS_TYPE_HIERARCHY if pass_type in pass_types), "Simple pass")
    features = [f"Pass-{subevent}-{accuracy}"]

    # In Wyscout, a pass is either an assist or a key pass (a pass that leads to a shot without a goal)
    if PassType.ASSIST in pass_types:
        features.append(f"Pass-{subevent}-assist")
    elif PassType.SHOT_ASSIST in pass_types:
        features.append(f"Pass-{subevent}-key pass")

    return features


def get_shot_features(event: Event) -> list[str]:
    """Map a StatsBomb shot to its Wyscout features."""
    if event.result == ShotResult.OWN_GOAL:
        return []

    on_target = event.result in SHOT_ON_TARGET
    accuracy = "accurate" if on_target else "not accurate"
    set_piece = event.get_qualifier_value(SetPieceQualifier)

    # Free-kick shots and penalties are Wyscout free-kick events. A penalty has only the not accurate tag
    if set_piece == SetPieceType.PENALTY:
        return ["Free Kick-Penalty" if on_target else "Free Kick-Penalty-not accurate"]
    if set_piece == SetPieceType.FREE_KICK:
        return [f"Free Kick-Free kick shot-{accuracy}"]

    return [f"Shot-Shot-{accuracy}"]


def get_duel_features(event: Event) -> list[str]:
    """
    Map a StatsBomb duel to its Wyscout features.

    Kloppy gives aerial duels the loose ball qualifier too, and 50/50s the ground qualifier, so the duel types are
    taken in order: aerial, loose ball and ground. StatsBomb ground duels are tackles made by the defending player.
    """
    accuracy = "accurate" if event.result == DuelResult.WON else "not accurate"
    duel_types = event.get_qualifier_values(DuelQualifier)

    if DuelType.AERIAL in duel_types:
        return [f"Duel-Air duel-{accuracy}"]
    if DuelType.LOOSE_BALL in duel_types:
        return [f"Duel-Ground loose ball duel-{accuracy}"]
    if DuelType.GROUND in duel_types:
        return [f"Duel-Ground defending duel-{accuracy}"]

    return []


def get_event_features(event: Event) -> list[str]:
    """
    Map a StatsBomb event to its Wyscout features.

    Some Wyscout features have no StatsBomb equivalent and are never produced: launches, failed accelerations,
    accurate or not accurate clearances (StatsBomb clearances have no outcome), and touches with feint, missed
    ball, opportunity or dangerous ball lost tags.
    """
    features = []

    if event.event_type == EventType.PASS:
        features += get_pass_features(event)
    elif event.event_type == EventType.SHOT:
        features += get_shot_features(event)
    elif event.event_type == EventType.DUEL:
        features += get_duel_features(event)
    elif event.event_type == EventType.TAKE_ON:
        # A dribble is the duel of the player with the ball
        accuracy = "accurate" if event.result == TakeOnResult.COMPLETE else "not accurate"
        features.append(f"Duel-Ground attacking duel-{accuracy}")
    elif event.event_type == EventType.FOUL_COMMITTED:
        features.append(FOUL_CARD_FEATURES.get(event.get_qualifier_value(CardQualifier), "Foul"))
    elif event.event_type == EventType.CLEARANCE:
        features.append("Others on the ball-Clearance")
    elif event.event_type == EventType.CARRY:
        features.append("Others on the ball-Acceleration-accurate")
    elif event.event_type == EventType.INTERCEPTION:
        features.append("Others on the ball-Touch-interception")

    # Actions in a StatsBomb "From Counter" play pattern; generic events such as ball receipts are excluded
    # because they are not actions in the Wyscout data used to train the weights
    if event.event_type != EventType.GENERIC and event.get_qualifier_value(CounterAttackQualifier):
        features.append("Others on the ball-Touch-counter attack")

    return features


def count_player_features(dataset: EventDataset) -> tuple[dict[str, Counter], dict[str, int]]:
    """
    Count the Wyscout features and the goals of each player in a match.

    Args:
        dataset: The event dataset of the match.

    Returns:
        Two dictionaries mapping player names to their feature counts and to their goals.
    """
    player_features = defaultdict(Counter)
    player_goals = defaultdict(int)

    for event in dataset.events:
        if event.period.id == 5 or event.player is None:
            continue

        player_features[event.player.name].update(get_event_features(event))
        if event.event_type == EventType.SHOT and event.result == ShotResult.GOAL:
            player_goals[event.player.name] += 1

    return player_features, player_goals


def get_match_playerank_scores(match_id: int) -> pd.DataFrame:
    """
    Calculate the PlayeRank score and rating of each outfield player in a match.

    Args:
        match_id: StatsBomb match ID.

    Returns:
        DataFrame with the rating, score, goals and feature counts of each player, ranked by rating.
    """
    players_info_df = match_data.get_players_info(match_id)
    dataset = match_data.load_match_data(match_id)
    feature_weights = load_feature_weights()
    players_position_dict = match_data.get_players_position_group(dataset)
    player_features, player_goals = count_player_features(dataset)

    playerank_list = []
    for player_info in players_info_df.itertuples():
        player_name = player_info.player_name

        # Goalkeepers are excluded, since PlayeRank was built for outfield players only
        if players_position_dict[player_name] == "Goalkeeper":
            continue

        features = player_features[player_name]
        goals = player_goals[player_name]
        playerank_score = sum(feature_weights.get(feature, 0.0) * count for feature, count in features.items())
        playerank_rating = playerank_score * (1 - ALPHA_GOALS) + goals * ALPHA_GOALS

        playerank_list.append(
            {
                "player": player_name,
                "nickname": player_info.nickname,
                "team": player_info.team_name,
                "playerank_rating": playerank_rating,
                "playerank_score": playerank_score,
                "minutes_played": player_info.minutes_played,
                "goals": goals,
                **dict(sorted(features.items())),
            }
        )

    playerank_df = pd.DataFrame(playerank_list).fillna(0)
    playerank_df = playerank_df.sort_values("playerank_rating", ascending=False).reset_index(drop=True)
    playerank_df.insert(0, "rank", range(1, len(playerank_df) + 1))

    return playerank_df


def get_tournament_playerank_scores(tournament: dict) -> pd.DataFrame:
    """Calculate PlayeRank scores for all matches in a tournament and aggregate results."""
    match_ids = tournaments.get_all_match_ids(tournament)

    match_playerank_dfs = []
    for match_id in tqdm(match_ids, desc=f"Calculating PlayerRank for matches in {tournament['label']}", ncols=150):
        match_playerank_df = get_match_playerank_scores(match_id)

        # Save match PlayerRank scores to CSV
        match_filename = paths.PLAYERANK_OUTPUT_DIR / tournament["label"] / f"match_{match_id}_playerank_scores.csv"
        match_playerank_df.to_csv(match_filename, index=False)
        match_playerank_dfs.append(match_playerank_df)

    all_matches_playerank_df = pd.concat(match_playerank_dfs, ignore_index=True).fillna(0)

    # Aggregate PlayerRank scores for players across all matches in the tournament
    sum_columns = [
        column for column in all_matches_playerank_df.columns if column not in ["rank", "player", "nickname", "team"]
    ]
    tournament_playerank_df = (
        all_matches_playerank_df.groupby(["player", "nickname", "team"], as_index=False)[sum_columns]
        .sum()
        .sort_values("playerank_rating", ascending=False)
        .reset_index(drop=True)
    )

    # Add rank column
    tournament_playerank_df.insert(0, "rank", range(1, len(tournament_playerank_df) + 1))

    # Add matches played column
    player_team_counts = all_matches_playerank_df.value_counts(["player", "nickname", "team"]).reset_index(name="matches_played")
    tournament_playerank_df = pd.merge(tournament_playerank_df, player_team_counts, how="left", on=["player", "nickname", "team"])

    # Save tournament PlayerRank scores to CSV
    tournament_filename = paths.PLAYERANK_OUTPUT_DIR / f"{tournament['label']}_playerank_scores.csv"
    tournament_playerank_df.to_csv(tournament_filename, index=False)

    return tournament_playerank_df


def main():
    # Calculate PlayeRank for National Team Tournaments
    for tournament in tqdm(
        tournaments.NATIONAL_TEAM_TOURNAMENTS,
        desc="Processing National Team Tournaments",
        ncols=150,
    ):
        get_tournament_playerank_scores(tournament)

    # Calculate PlayeRank for European Club Leagues
    for tournament in tqdm(
        tournaments.EUROPEAN_CLUB_LEAGUES,
        desc="Processing European Club Leagues",
        ncols=150,
    ):
        get_tournament_playerank_scores(tournament)


if __name__ == "__main__":
    main()
