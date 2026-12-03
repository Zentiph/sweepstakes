# Resources

Scripts for running the agent comparison experiments and plotting the results. Run them from the **repository root**, with the virtual environment active and the package installed (`pip install -e code`). Plotting also needs matplotlib:

```bash
pip install -r resources/requirements.txt
```

| File                 | Purpose                                                |
| -------------------- | ------------------------------------------------------ |
| `run_experiments.py` | Runs the agent comparisons and saves the results as CSV |
| `plot_results.py`    | Turns those results into charts                         |
| `requirements.txt`   | Extra packages for plotting (matplotlib)                |

Typical use:

```bash
python resources/run_experiments.py
python resources/plot_results.py
```

## run_experiments.py

Has all four agents play the same seeded boards for each configuration, exactly like `python -m sweepstakes --mode compare`, and saves the results.

| Experiment     | Configurations                                                              | Games each      |
| -------------- | --------------------------------------------------------------------------- | --------------- |
| `difficulty`   | Beginner (9x9, 10), intermediate (16x16, 40), expert (30x16, 99), all k = 1 | 500 / 300 / 200 |
| `stack_scaled` | 16x16, k = 1, 2, 3, 4 with 40, 50, 60, 70 mines                             | 200             |

`stack_scaled` raises the mine count with k. A fixed count would spread the same mines over fewer cells as k grows, making boards easier rather than harder. Raising it by 10 per step keeps the strongest agents above 0% wins at every k (20 per step left every agent at 0% from k = 3 on).

```bash
python resources/run_experiments.py                # both experiments
python resources/run_experiments.py difficulty     # just one
python resources/run_experiments.py --games 20     # quick trial with fewer games
python resources/run_experiments.py --list         # show the configurations
```

**Gives:** for each configuration, `data/results/<experiment>/<name>.csv` with one row per agent per game, and `<name>_summary.csv` with one row per agent (mean, median, and best for each metric). The columns match compare mode's CSV output (see the main README). It also prints the comparison table after each configuration.

- Game `i` uses board seed `i` and agent seed `i` for every agent. Change the starting seeds with `--seed` and `--agent-seed`.
- A configuration already saved with the same agents and game count is skipped, so a stopped run resumes when started again. A saved run with a different game count, like a quick trial, is replaced. `--force` reruns everything.
- A full run takes about 15 minutes, mostly `stack_scaled` at k = 3 and 4.

## plot_results.py

Reads the per-game CSVs from `data/results/` and plots each experiment:

- `difficulty`: grouped bars, one group per board.
- `stack_scaled`: lines over max stack (k).

```bash
python resources/plot_results.py                   # both experiments
python resources/plot_results.py stack_scaled      # just one
```

**Gives:** in `data/figures/<experiment>/`:

- `win_rate.png`, `cleared.png`, `guesses.png`
- `time_per_reveal.png`, `nodes.png`, `backtracks.png` (log scale; nodes and backtracks only show the agents that search)
- `overview.png`: win rate above safe cells cleared, sharing the x axis, so losses still show how far each agent got
- `aggregate.csv`: every plotted mean and its standard error

Error bars show one standard error. Each title names the number of games per point and the board settings shared by every point. `--results` and `--out` change the folders, and `--dpi` sets the resolution (default 200).

Charts use the dark presentation palette by default, with a fixed color for each agent: probabilistic blue, csp green, rule_based orange, random gray. `--theme default` uses matplotlib's light default look instead.
