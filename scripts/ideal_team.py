"""
Compare the model rankings with the official team of the season or tournament.

For each tournament, the ideal team players are located in the ranking of each model, among the players above
the minimum playing time, using total, per 90 minutes and per match scores. Tied players share the same position,
and goalkeepers have no position in the models that do not evaluate them (PlayeRank and Pentagonal Score).

Two outputs are generated, combining the three types of score:
- A summary table with the number of ideal team players among the top 22 of each model ranking, also saved as a
  figure for presentations.
- One table per tournament with the positions of each ideal team player in each model.
"""

import matplotlib.pyplot as plt
import pandas as pd

from config import paths, tournaments
from config.ideal_teams import IDEAL_TEAMS
from scripts.main import EVALUATION_MODELS_INFO
from scripts.utils import aggregate_player_scores, filter_players_by_minutes, normalize_performance_scores

TOP_K = 22

# Column group names of the combined tables, in the order of the score types
SCORE_TYPE_HEADERS = {"total": "Total", "per_90": "P90", "per_match": "Por partido"}


def get_model_ranking(model_info: dict, tournament: dict[str, str | int], score_type: str) -> pd.DataFrame:
    """Rank the players above the minimum playing time of a tournament by their model score."""
    files = list(model_info["output_directory"].glob(f"{tournament['label']}_*.csv"))
    df = aggregate_player_scores(pd.concat([pd.read_csv(file) for file in files]), model_info["performance_score"])
    df = filter_players_by_minutes(df, tournament)
    ranking = normalize_performance_scores(df, model_info["performance_score"], score_type=score_type)

    # Tied players share the best position of their group (e.g., 1, 2, 2, 4)
    ranking["position"] = ranking["performance_score"].rank(ascending=False, method="min").astype(int)

    return ranking.set_index("player")


def get_ideal_team_positions(tournament: dict[str, str | int], score_type: str) -> pd.DataFrame:
    """Get the position of each ideal team player in each model."""
    ideal_players = IDEAL_TEAMS[str(tournament["label"])]["players"]
    positions_df = pd.DataFrame(index=ideal_players)
    positions_df["nickname"] = None

    for model_info in EVALUATION_MODELS_INFO.values():
        model = model_info["short_name"]
        ranking = get_model_ranking(model_info, tournament, score_type)

        # Only goalkeepers can be missing, in the models that do not evaluate them
        missing_players = [player for player in ideal_players if player not in ranking.index]
        if any(player != ideal_players[0] for player in missing_players):
            raise ValueError(f"{tournament['label']} | {model}: ideal team players not found {missing_players}")

        found_players = [player for player in ideal_players if player in ranking.index]
        positions_df.loc[found_players, "nickname"] = ranking.loc[found_players, "nickname"]
        positions_df[model] = ranking["position"].reindex(ideal_players).astype("Int64")

    return positions_df.rename_axis("player").reset_index()


def count_players_in_top_k(positions_df: pd.DataFrame) -> dict[str, int]:
    """Count the ideal team players in the top positions of each model ranking."""
    model_columns = [info["short_name"] for info in EVALUATION_MODELS_INFO.values()]
    return {model: int((positions_df[model].dropna() <= TOP_K).sum()) for model in model_columns}


def format_positions(values: list) -> str:
    """Join the values of a player or tournament for each type of score, e.g. '3 / 15 / 7'."""
    return " / ".join("---" if pd.isna(value) else str(value) for value in values)


def summary_to_latex(summary_df: pd.DataFrame) -> str:
    """Write the LaTeX summary table with one row per tournament and one column group per type of score."""
    model_columns = [info["short_name"] for info in EVALUATION_MODELS_INFO.values()]
    column_groups = " | ".join([" ".join(["c"] * len(model_columns))] * len(SCORE_TYPE_HEADERS))
    group_headers = [
        f"\\multicolumn{{{len(model_columns)}}}{{c{'|' if index < len(SCORE_TYPE_HEADERS) - 1 else ''}}}"
        f"{{\\textbf{{{header}}}}}"
        for index, header in enumerate(SCORE_TYPE_HEADERS.values())
    ]

    lines = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\small",
        "    \\setlength{\\tabcolsep}{3pt}",
        f"    \\begin{{tabular}}{{l | {column_groups}}}",
        "        & " + " & ".join(group_headers) + " \\\\",
        "        \\textbf{Competencia} & " + " & ".join(model_columns * len(SCORE_TYPE_HEADERS)) + " \\\\ \\hline",
    ]
    for _, row in summary_df.iterrows():
        values = [str(row[f"{score_type}_{model}"]) for score_type in SCORE_TYPE_HEADERS for model in model_columns]
        lines.append(f"        {row['tournament']} & " + " & ".join(values) + " \\\\")
    lines += [
        "    \\end{tabular}",
        f"    \\caption{{Jugadores del equipo ideal entre los {TOP_K} primeros del ranking de cada modelo}}",
        "    \\label{tab:ideal-team-summary}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def save_summary_figure(summary_df: pd.DataFrame) -> None:
    """Save the summary table as a figure for presentations, with a note on the models without goalkeepers."""
    model_columns = [info["short_name"] for info in EVALUATION_MODELS_INFO.values()]
    cell_text = [
        [format_positions([row[f"{score_type}_{model}"] for score_type in SCORE_TYPE_HEADERS]) for model in model_columns]
        for _, row in summary_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(11, 0.45 * len(summary_df) + 1.8))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        rowLabels=summary_df["tournament"].values,
        colLabels=model_columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    ax.set_title(
        f"Jugadores del equipo ideal entre los {TOP_K} primeros de cada modelo "
        f"({' / '.join(SCORE_TYPE_HEADERS.values())})",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.02,
        "PlayeRank (PR) y Pentagonal Score (PS) no evalúan arqueros, por lo que su máximo es 10 jugadores.",
        ha="center",
        fontsize=9,
    )

    for format in ["pdf", "png"]:
        output_dir = paths.FIGURES_OUTPUT_DIR / "ideal_team" / format
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"ideal_team_summary.{format}", bbox_inches="tight")
    plt.close(fig)


def positions_to_latex(positions_df: pd.DataFrame, tournament: dict[str, str | int]) -> str:
    """Write a LaTeX table with one row per ideal team player and the positions of each type of score per model."""
    model_columns = [info["short_name"] for info in EVALUATION_MODELS_INFO.values()]
    tournament_name = str(tournament["display_name"])
    score_names = " / ".join(SCORE_TYPE_HEADERS.values())

    lines = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\small",
        "    \\begin{tabular}{l | " + " ".join(["c"] * len(model_columns)) + "}",
        f"        \\textbf{{{tournament_name}}} & " + " & ".join(model_columns) + " \\\\ \\hline",
    ]
    for _, row in positions_df.iterrows():
        values = [
            format_positions([row[f"{score_type}_{model}"] for score_type in SCORE_TYPE_HEADERS])
            for model in model_columns
        ]
        lines.append(f"        {row['nickname']} & " + " & ".join(values) + " \\\\")
    lines += [
        "    \\end{tabular}",
        f"    \\caption{{Posición del equipo ideal de {tournament_name} en cada modelo ({score_names})}}",
        f"    \\label{{tab:ideal-team-{tournament['label']}}}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    output_dir = paths.OUTPUT_DIR / "comparisons" / "ideal_team"
    output_dir.mkdir(parents=True, exist_ok=True)
    latex_dir = paths.OUTPUT_DIR / "comparisons" / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    position_blocks = []

    for tournament in tournaments.ALL_TOURNAMENTS:
        if str(tournament["label"]) not in IDEAL_TEAMS:
            continue

        # One column per type of score and model, e.g. "per_90_VAEP"
        positions_df = None
        summary_row = {"tournament": tournament["display_name"]}
        for score_type in SCORE_TYPE_HEADERS:
            score_positions_df = get_ideal_team_positions(tournament, score_type)
            summary_row.update(
                {f"{score_type}_{model}": count for model, count in count_players_in_top_k(score_positions_df).items()}
            )
            score_positions_df = score_positions_df.rename(
                columns=lambda column: column if column in ["player", "nickname"] else f"{score_type}_{column}"
            )
            if positions_df is None:
                positions_df = score_positions_df
            else:
                positions_df = positions_df.merge(score_positions_df.drop(columns="nickname"), on="player")

        positions_df.to_csv(output_dir / f"{tournament['label']}_ideal_team.csv", index=False)
        position_blocks.append(positions_to_latex(positions_df, tournament))
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "ideal_team_summary.csv", index=False)
    save_summary_figure(summary_df)

    model_columns = [info["short_name"] for info in EVALUATION_MODELS_INFO.values()]
    for score_type, header in SCORE_TYPE_HEADERS.items():
        score_columns = {f"{score_type}_{model}": model for model in model_columns}
        print(f"\nIdeal team players in the top {TOP_K} ({header})")
        print(summary_df[["tournament", *score_columns]].rename(columns=score_columns).to_string(index=False))

    latex_path = latex_dir / "ideal_team_tables.tex"
    latex_path.write_text("\n\\bigskip\n".join([summary_to_latex(summary_df), *position_blocks]) + "\n", encoding="utf-8")
    print(f"\nLaTeX tables saved to {latex_path}")


if __name__ == "__main__":
    main()
