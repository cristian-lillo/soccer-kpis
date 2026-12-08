"""Print a summary of the ten StatsBomb competition-season datasets used."""

import json

import pandas as pd
from socceraction.data.statsbomb import StatsBombLoader
from tqdm import tqdm

from config import paths, tournaments
from config.tournaments import ALL_TOURNAMENTS
from scripts.utils import get_min_minutes_threshold


def main() -> None:
    selected_tournaments = {
        (int(tournament["competition_id"]), int(tournament["season_id"])) for tournament in ALL_TOURNAMENTS
    }
    match_files = list(paths.STATSBOMB_MATCHES_DIR.rglob("*.json"))

    match_ids: set[int] = set()
    player_ids: set[int] = set()
    event_count = 0

    for path in match_files:
        for match in json.loads(path.read_text(encoding="utf-8")):
            competition_id = int(match["competition"]["competition_id"])
            season_id = int(match["season"]["season_id"])
            if (competition_id, season_id) in selected_tournaments:
                match_ids.add(int(match["match_id"]))

    for match_id in match_ids:
        lineup_path = paths.STATSBOMB_LINEUPS_DIR / f"{match_id}.json"
        event_path = paths.STATSBOMB_EVENTS_DIR / f"{match_id}.json"

        if not lineup_path.exists() or not event_path.exists():
            raise FileNotFoundError(f"Missing StatsBomb files for match {match_id}: {lineup_path} or {event_path}")

        for team in json.loads(lineup_path.read_text(encoding="utf-8")):
            for player in team.get("lineup", []):
                if player.get("player_id") is not None:
                    player_ids.add(int(player["player_id"]))

        event_count += len(json.loads(event_path.read_text(encoding="utf-8")))

    print(f"Competencias: {len(ALL_TOURNAMENTS)}")
    print(f"Temporadas/ediciones: {len(selected_tournaments)}")
    print(f"Partidos: {len(match_ids)}")
    print(f"Jugadores: {len(player_ids)}")
    print(f"Eventos: {event_count}")

    print_players_by_competition()


def print_players_by_competition() -> None:
    """Print the players who played in each competition and those above its minimum playing time."""
    SBL = StatsBombLoader(getter="local", root=str(paths.STATSBOMB_DIR))
    rows = []

    for tournament in tqdm(ALL_TOURNAMENTS, desc="Counting players by competition", ncols=150):
        match_ids = tournaments.get_all_match_ids(tournament)
        players_df = pd.concat([SBL.players(game_id=match_id) for match_id in match_ids], ignore_index=True)

        # Add the minutes of each player across all matches, even if the player changed teams
        minutes_by_player = players_df.groupby("player_id")["minutes_played"].sum()
        min_minutes = get_min_minutes_threshold(tournament)

        rows.append(
            {
                "Competencia": tournament["display_name"],
                "Jugadores": int((minutes_by_player > 0).sum()),
                "Minutos mínimos": min_minutes,
                "Jugadores sobre el mínimo": int((minutes_by_player >= min_minutes).sum()),
            }
        )

    print()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
