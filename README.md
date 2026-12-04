## Results.py

run: python results.py


`results.py` quickly prints the core numerical results of all three games in the terminal: for every
model and format, how many of the 20 shared boards it answers correctly (Gemini: the mean of its 5
repeats), plus Gemini's invalid answers and how often its repeats agree. 
It reads `output/results/<game>_answers.csv`, which the last cell of each notebook writes: one row per
model, format, run and board, with the answer and whether it is correct. Until a notebook has been run,
`results.py` says which one is missing.

It also saves three charts (Matplotlib) to `output/figures/`:

- `correct_by_format.png`: correct answers per format for each model, one panel per game. The line on
  Gemini's bar runs from its lowest to its highest score over the 5 repeats.
- `gemini_by_board.png`: for every board and format, how many of Gemini's 5 repeats were correct. Colors
  that change along a row show a format effect; cells that are neither 0 nor 5 show ordinary noise.
- `gemini_agreement.png`: for each format and game, the share of boards where all 5 repeats gave the
  same answer.

After running the notebooks in Colab, keep the three CSV files in `output/results/` with the code, so
`python results.py` works without rerunning anything.

## Running the notebooks

Use Python 3.14 and install the packages with `python -m pip install -r requirements.txt`. Then open a
notebook, select that environment, and run all cells.

### In Google Colab

1. Upload the project folder to Google Drive at `MyDrive/comp345project`, including `data/`. You can leave
   out `.venv/`, `archive/`, and the 310 MB `data/chess/lichess_db_puzzle.csv.zst`.
2. Open a notebook from Drive in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. In the Secrets panel (key icon in the left sidebar), add `GEMINI_API_KEY` and allow the notebook to use it.
4. If the folder is somewhere else, change the path in the first cell.
5. Run all cells. The first cell mounts Drive, moves into the project folder and reads the key; the chess
   notebook also installs `chess` and `zstandard`. Colab's own NumPy, PyTorch, Matplotlib, and Pillow are
   used, so exact digits can differ slightly from a local run.
