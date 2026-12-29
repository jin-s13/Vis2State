<h1 align="center">Vis2State</h1>

<p align="center">
  <strong>Visual Reasoning through Executable State Abstractions</strong><br>
  Sheng Jin &nbsp;·&nbsp; Wentao Liu &nbsp;·&nbsp; Chen Qian
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.07397">arXiv</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.07397">PDF</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a>
</p>

Vis2State lets a vision-language model solve visual puzzles without additional training. For each puzzle, the model inspects the image, decides what to record in a JSON state and writes `solve(state)` in Python.

![A vision-language model inspects an image, builds a state and executes a solver. Feedback lets it revise the state or the program before answering.](assets/overview.png)

<p align="center"><em><a href="https://arxiv.org/html/2611.07397v1#S2.F2">Figure 2</a> from the paper. The model can revise the state and the solver independently.</em></p>

In a maze, the **state** might be a grid of walls and passages. The **solver** searches the grid for a path. If the path crosses a wall, the [agent](vis2state/agent.py) can [inspect the disputed cell](vis2state/measurement_contracts.py), correct the grid and [rerun the same search](vis2state/executor.py). All four benchmarks use [one prompt](vis2state/prompts/vis2state.txt), with no predefined state schema or puzzle-specific solver.

## Results

With **DeepSeek V4.1 Flash**, Vis2State improved accuracy over direct chain-of-thought prompting by **8.1–15.5 percentage points** across 5,968 questions.

| Benchmark | Questions | Direct CoT | Vis2State | Gain (pp) |
| --- | ---: | ---: | ---: | ---: |
| AlgoPuzzleVQA | 1,800 | 82.3% | **97.8%** | +15.5 |
| VisualPuzzles | 1,168 | 61.6% | **75.0%** | +13.4 |
| VisuLogic | 1,000 | 35.5% | **49.1%** | +13.6 |
| PuzzleVQA | 2,000 | 85.2% | **93.3%** | +8.1 |

The paper reports [paired gains and confidence intervals](https://arxiv.org/html/2611.07397v1#S4.T6) and [accuracy for each method](https://arxiv.org/html/2611.07397v1#S4.T7). This repository implements the Vis2State runs.

## Quick start

Try the [offline demo](vis2state/demo.py) on Linux or macOS with Python 3.11 or 3.12. It needs no dataset or API key.

```bash
git clone https://github.com/jin-s13/Vis2State.git
cd Vis2State
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[parquet]'
vis2state demo
```

The demo uses a scripted model to read a pixel from a red square and run `solve(state)`. It should finish with `Answer: A`.

The `parquet` extra supports VisualPuzzles and the test suite. Run the tests with `python -m unittest discover -s tests`.

## Evaluation

The [evaluation harness](vis2state/harness) prepares each benchmark, runs the agent and scores its answers. The repository contains no benchmark data, saved predictions or model trajectories.

### Get the data

Download the linked revision of the benchmark you want to run. Point `--source` at the directory containing the listed files. Use regular files with the full contents, including any Git LFS objects.

| Dataset | Questions | Source directory and required files |
| --- | ---: | --- |
| [AlgoPuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/AlgoPuzzleVQA) | 1,800 | `AlgoPuzzleVQA/` with `data/*.json` and `data/images/` |
| [VisualPuzzles](https://huggingface.co/datasets/neulab/VisualPuzzles/tree/e6bc28fb1adcd27f25476b917e8c35c67b64027b/data) | 1,168 | Dataset root with `data/train-00000-of-00001.parquet` |
| [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic/tree/3e483f8cca0bc766ecc5f70299f2b8a34b5035ca) | 1,000 | Dataset root with `data.jsonl` and `images.zip` |
| [PuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/PuzzleVQA) | 2,000 | `PuzzleVQA/` with `data/*.json` and images at their paths relative to `data/` |

### Prepare and check inputs

This example assumes LLM-PuzzleTest is checked out next to this repository. Both commands run offline.

```bash
DATASET=AlgoPuzzleVQA
SOURCE="../LLM-PuzzleTest/$DATASET"
INPUT="data/$DATASET"
RUN="runs/$DATASET"

vis2state prepare --dataset "$DATASET" --source "$SOURCE" --output "$INPUT"
vis2state run --data "$INPUT/public.json" --all --dry-run
```

[Preparation](vis2state/harness/prepare.py) checks IDs, ordering, options, categories and labels. It writes questions and images separately from `gold.json`. The dry run checks each image and builds the first model request offline.

### Run the model

Live evaluation requires Linux. Set `API_KEY` in the environment for a Volcengine Ark account with access to `deepseek-v4-1-flash-260910`. Requests send the question, images and interaction history to the provider and incur charges.

Run in an isolated environment without sensitive files. Restrict network access to the model endpoint. The executor runs model-generated Python in a subprocess. Its syntax checks and resource limits alone cannot contain hostile code.

```bash
vis2state run --data "$INPUT/public.json" --all --live --output "$RUN"
```

- Use a fresh output directory per run. The harness saves submissions, status and checksums. Tool traces stay in memory.
- For one question, replace `--all` with `--sample-id ID` from `public.json`.
- After a transport failure, add `--resume` to verify completed submissions and retry the interrupted question. Retries may incur charges. Resume and score with the same code revision, inputs and settings.

### Score the answers

```bash
vis2state score --data "$INPUT/public.json" --gold "$INPUT/gold.json" \
  --run "$RUN" --output "$RUN/score.json"
```

The [scorer](vis2state/harness/score.py) reports overall and per-category accuracy and the number of randomly completed answers. Add `--test-cohort` for a single question. To score external predictions, replace `--run "$RUN"` with `--submissions PATH` and supply a JSON array in `public.json` order. Each prediction needs `id`, `status` set to `received` and `content` set to one uppercase option letter.

### Evaluation settings

- **Ordering.** AlgoPuzzleVQA uses seed `2026082802`. The other benchmarks follow their source order.
- **Budget.** The [model](vis2state/config.py) runs with thinking enabled, up to 22 calls and 1,800 seconds per question. A response truncated at 65,536 tokens consumes one call. The agent discards the partial output and can try again within budget.
- **Missing answers.** For each explicit `no_prediction` outcome, including timeouts, the scorer draws a displayed option uniformly. It uses `Random(0)` per dataset in ascending sample ID order. Missing, duplicate or invalid records stop scoring.

Hosted model responses and timeouts can vary between runs.

## Citation

If you use Vis2State in your research, please cite [our paper](https://arxiv.org/abs/2611.07397).

```bibtex
@misc{jin2026vis2state,
  title         = {{Vis2State}: Visual Reasoning through Executable State Abstractions},
  author        = {Jin, Sheng and Liu, Wentao and Qian, Chen},
  year          = {2026},
  eprint        = {2611.07397},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.07397}
}
```

## License

The code is released under the [MIT License](LICENSE). Each benchmark is distributed separately by its authors.
