"""Event counts shared by the models."""

from enum import Enum

from kloppy.domain import (
    CardType,
    DuelQualifier,
    DuelResult,
    DuelType,
    Event,
    EventDataset,
    EventType,
    Qualifier,
    ResultType,
    ShotResult,
    Time,
)


def calculate_metric_for_player_dataset(
    dataset: EventDataset,
    type_filter: list[EventType] | EventType | None = None,
    result_filter: list[ResultType] | ResultType | None = None,
    qualifier_filter: list[Enum] | Enum | None = None,
    card_filter: list[CardType] | CardType | None = None,
    exclude_qualifier: bool = False,
) -> int:
    """
    Count the number of specific events for a player in the dataset.

    Args:
        dataset: The specific player's event dataset.
        type_filter: The event type to filter for (e.g., EventType.PASS, EventType.SHOT).
        result_filter: The result or list of results of the event to filter for (e.g., PassResult.COMPLETE).
        qualifier_filter: The qualifier or list of qualifiers to count (e.g., PassType.ASSIST).
        card_filter: The card type or list of card types to filter for (e.g., CardType.FIRST_YELLOW, CardType.RED).
        exclude_qualifier: If True, counts events that do not have the specified qualifier(s).

    Returns:
        The count of the specified event.
    """

    def compare_type_filter(
        event_type: EventType,
        type_filter: list[EventType] | EventType | None,
    ) -> bool:
        """Compare the event type with the type filter."""
        if type_filter is None:
            return True
        if isinstance(type_filter, list):
            return event_type in type_filter
        return event_type == type_filter

    def compare_result_filter(
        event_result: ResultType,
        result_filter: list[ResultType] | ResultType | None,
    ) -> bool:
        """Compare the event result with the result filter."""
        if result_filter is None:
            return True
        if not hasattr(event_result, "value"):
            return False
        if isinstance(result_filter, list):
            return event_result in result_filter
        return event_result == result_filter

    def compare_qualifier_filter(
        event_qualifiers: list[Qualifier] | None,
        qualifier_filter: list[Qualifier] | Qualifier | None,
        exclude_qualifier: bool,
    ) -> bool:
        """Compare the event qualifiers with the qualifier filter."""
        if qualifier_filter is None:
            return True
        if not hasattr(event_qualifiers, "__iter__"):
            return False
        if isinstance(qualifier_filter, list):
            has_match = any(q.value in qualifier_filter for q in event_qualifiers)  # type: ignore
        else:
            has_match = any(q.value == qualifier_filter for q in event_qualifiers)  # type: ignore

        return not has_match if exclude_qualifier else has_match

    def compare_card_filter(
        event: Event,
        card_filter: list[CardType] | CardType | None,
    ):
        """Compare the event card type with the card filter."""
        if card_filter is None:
            return True
        if not hasattr(event, "card_type"):
            return False
        if isinstance(card_filter, list):
            return event.card_type in card_filter  # type: ignore
        return event.card_type == card_filter  # type: ignore

    filtered_dataset = dataset.filter(
        lambda event: (
            event.period.id != 5
            and compare_type_filter(event.event_type, type_filter)
            and compare_result_filter(event.result, result_filter)  # type: ignore
            and compare_qualifier_filter(event.qualifiers, qualifier_filter, exclude_qualifier)  # type: ignore
            and compare_card_filter(event, card_filter)  # type: ignore
        )
    )

    return len(filtered_dataset.events)


def calculate_generic_metric_for_dataset(
    dataset: EventDataset,
    event_name: str | None = None,
    qualifier_type: type[Qualifier] | None = None,
) -> int:
    """
    Count the number of specific generic events for a dataset.

    Args:
        dataset: The specific player's event dataset.
        event_name: Name of a generic event to filter for (e.g., "Foul Won", "Offside").
        qualifier_type: Boolean qualifier the event must have set to True (e.g., CounterAttackQualifier).

    Returns:
        The count of the specified event.
    """
    filtered_dataset = dataset.filter(
        lambda event: (
            event.period.id != 5
            and (event_name is None or (event.event_type == EventType.GENERIC and event.event_name == event_name))
            and (qualifier_type is None or bool(event.get_qualifier_value(qualifier_type)))  # type: ignore
        )
    )

    return len(filtered_dataset.events)


def get_match_goals(dataset: EventDataset) -> list[tuple[Time, str]]:
    """
    Get the time and the scoring team of each goal in a match, including own goals.

    Args:
        dataset: The event dataset of the match.

    Returns:
        A list of tuples with the time of the goal and the name of the scoring team.
    """
    home_team, away_team = dataset.metadata.teams
    match_goals = []

    for event in dataset.events:
        if event.period.id == 5 or event.event_type != EventType.SHOT:
            continue

        if event.result == ShotResult.GOAL:  # type: ignore
            match_goals.append((event.time, event.team.name))
        elif event.result == ShotResult.OWN_GOAL:  # type: ignore
            opponent_team = away_team if event.team == home_team else home_team
            match_goals.append((event.time, opponent_team.name))

    return match_goals


def get_teams_goals(dataset: EventDataset) -> dict[str, int]:
    """
    Count the goals scored by each team in a match, including the own goals of the opponent.

    Args:
        dataset: The event dataset of the match.

    Returns:
        A dictionary mapping team names to their goals.
    """
    teams_goals = {team.name: 0 for team in dataset.metadata.teams}

    for _, scoring_team in get_match_goals(dataset):
        teams_goals[scoring_team] += 1

    return teams_goals


def calculate_tackles_for_dataset(dataset: EventDataset, result: DuelResult) -> int:
    """
    Count the tackles with a given result in a dataset.

    Kloppy marks StatsBomb tackles as ground duels, but also 50/50s (with the loose ball qualifier), which are
    not tackles and are left out.

    Args:
        dataset: The event dataset of a player or a team.
        result: The result of the tackle (e.g., DuelResult.WON).

    Returns:
        The count of tackles with that result.
    """
    filtered_dataset = dataset.filter(
        lambda event: (
            event.period.id != 5
            and event.event_type == EventType.DUEL
            and event.result == result
            and DuelType.GROUND in event.get_qualifier_values(DuelQualifier)
            and DuelType.LOOSE_BALL not in event.get_qualifier_values(DuelQualifier)
        )
    )

    return len(filtered_dataset.events)
