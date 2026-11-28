"""Print the core numerical results of the project.

Run: python results.py

Each notebook saves every answer to output/results/<game>_answers.csv (one row per model, format, run and
board). This file trains nothing and calls no API; it only reads those files. It also saves charts of the
same numbers to output/figures/.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save the charts to files without opening windows.
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent / "output" / "results"
GAMES = [
    ("tic_tac_toe", "tic_tac_toe.ipynb", "Tic-tac-toe: has X already won?"),
    ("connect4", "connect_four.ipynb", "Connect Four: can X force a win with perfect play?"),
    ("chess", "chess.ipynb", "Chess: which move checkmates in one?"),
]
MODELS = ["mlp", "cnn", "transformer", "gemini"]
FORMATS = ["native", "ascii", "coordinates", "string", "image"]
GEMINI_FORMATS = FORMATS[1:]
COLORS = {"mlp": "#2a78d6", "cnn": "#eb6834", "transformer": "#1baf7a", "gemini": "#6250d6"}
FIGURES_DIR = Path(__file__).parent / "output" / "figures"
results = {}  # game -> its rows, for the charts


def correct_per_run(rows, model, fmt):
    """Correct answers out of the shared boards, one number per run."""
    counts = {}
    for row in rows:
        if row["model"] == model and row["format"] == fmt:
            counts[row["run"]] = counts.get(row["run"], 0) + int(row["correct"])
    return list(counts.values())


for game, notebook, question in GAMES:
    path = RESULTS_DIR / f"{game}_answers.csv"
    print()
    print(question)
    if not path.exists():
        print(f"  No results yet: run {notebook} first.")
        continue
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    results[game] = rows
    n_boards = len({row["board"] for row in rows})

    # Correct answers out of the shared boards. Gemini: the mean over its repeats.
    print(f"  Correct answers out of {n_boards} shared boards (Gemini: mean of its repeats)")
    print("  " + f"{'':12s}" + "".join(f"{fmt:>13s}" for fmt in FORMATS))
    for model in MODELS:
        line = f"  {model:12s}"
        for fmt in FORMATS:
            scores = correct_per_run(rows, model, fmt)
            if not scores:
                line += f"{'-':>13s}"
            else:
                mean = sum(scores) / len(scores)
                line += f"{f'{mean:g}/{n_boards}':>13s}"
        print(line)

    # Gemini: invalid answers, and how often its repeats all agree (ordinary noise).
    gemini = [row for row in rows if row["model"] == "gemini"]
    if gemini:
        n_repeats = len({row["run"] for row in gemini})
        invalid = sum(row["answer"] == "Invalid response" for row in gemini)
        answers = {}
        for row in gemini:
            answers.setdefault((row["board"], row["format"]), set()).add(row["answer"])
        agree = sum(len(found) == 1 for found in answers.values())
        print(f"  Gemini: {n_repeats} repeats per question, {invalid}/{len(gemini)} answers invalid")
        print(f"  Gemini repeats all agree on {agree}/{len(answers)} board-format pairs "
              f"({agree / len(answers):.0%})")



if results:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    titles = {game: question for game, _, question in GAMES}

    # 1. Correct answers per format and model, one panel per game. The line on Gemini's bar is the
    #    lowest and highest score over its repeats.
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.5), squeeze=False)
    width = 0.2
    for ax, (game, rows) in zip(axes[0], results.items()):
        n_boards = len({row["board"] for row in rows})
        for m, model in enumerate(MODELS):
            for f, fmt in enumerate(FORMATS):
                scores = correct_per_run(rows, model, fmt)
                if not scores:
                    continue
                x = f + (m - 1.5) * width
                ax.bar(x, sum(scores) / len(scores), width * 0.9, color=COLORS[model], label=model)
                if len(scores) > 1:
                    ax.plot([x, x], [min(scores), max(scores)], color="#0b0b0b", linewidth=1.5)
        ax.set_xticks(range(len(FORMATS)))
        ax.set_xticklabels(FORMATS)
        ax.set_ylim(0, n_boards)
        ax.set_ylabel(f"Correct out of {n_boards} boards")
        ax.set_title(titles[game], fontsize=10)
        ax.grid(axis="y", color="#e5e4e0")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=len(MODELS), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "correct_by_format.png", dpi=150)
    plt.close(fig)

    # 2. Gemini on each board and format: how many of its repeats were correct. A board that changes
    #    color across a row is a format effect; a cell that is neither 0 nor all repeats is noise.
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 6), squeeze=False)
    for ax, (game, rows) in zip(axes[0], results.items()):
        gemini = [row for row in rows if row["model"] == "gemini"]
        if not gemini:
            ax.set_axis_off()
            continue
        boards = sorted({int(row["board"]) for row in gemini})
        n_repeats = len({row["run"] for row in gemini})
        grid = [[0] * len(GEMINI_FORMATS) for _ in boards]
        for row in gemini:
            grid[boards.index(int(row["board"]))][GEMINI_FORMATS.index(row["format"])] += int(row["correct"])
        image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=n_repeats, aspect="auto")
        for b in range(len(boards)):
            for f in range(len(GEMINI_FORMATS)):
                ax.text(f, b, grid[b][f], ha="center", va="center", fontsize=8,
                        color="white" if grid[b][f] > n_repeats / 2 else "#0b0b0b")
        ax.set_xticks(range(len(GEMINI_FORMATS)))
        ax.set_xticklabels(GEMINI_FORMATS, rotation=30)
        ax.set_yticks(range(len(boards)))
        ax.set_yticklabels(boards, fontsize=8)
        ax.set_ylabel("Board")
        ax.set_title(titles[game].split(":")[0], fontsize=10)
        fig.colorbar(image, ax=ax, label=f"Correct out of {n_repeats} repeats")
    fig.suptitle("Gemini: correct repeats per board and format")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "gemini_by_board.png", dpi=150)
    plt.close(fig)

    # 3. Gemini's noise per format: the share of boards where all repeats gave the same answer.
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(results)
    for g, (game, rows) in enumerate(results.items()):
        answers = {}
        for row in rows:
            if row["model"] == "gemini":
                answers.setdefault((row["format"], row["board"]), set()).add(row["answer"])
        if not answers:
            continue
        shares = []
        for fmt in GEMINI_FORMATS:
            found = [len(a) == 1 for (f, _), a in answers.items() if f == fmt]
            shares.append(100 * sum(found) / len(found))
        x = [f + (g - (len(results) - 1) / 2) * width for f in range(len(GEMINI_FORMATS))]
        ax.bar(x, shares, width * 0.9, color=list(COLORS.values())[g], label=titles[game].split(":")[0])
    ax.set_xticks(range(len(GEMINI_FORMATS)))
    ax.set_xticklabels(GEMINI_FORMATS)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Boards where all repeats agree (%)")
    ax.set_title("Gemini: same answer on every repeat", fontsize=10)
    ax.grid(axis="y", color="#e5e4e0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "gemini_agreement.png", dpi=150)
    plt.close(fig)

    print()
    print("Charts saved to", FIGURES_DIR)
