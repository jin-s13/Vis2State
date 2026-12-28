# Vis2State

[Paper](https://arxiv.org/abs/2611.07397) · [Citation](#citation)

Vis2State solves visual puzzles using a JSON state and a Python function, `solve(state)`. For a maze, the state might be a grid of walls and passages, and the function might search for a path. If the path looks wrong, the model can inspect the image again, correct the grid and rerun the search.

The [agent](vis2state/agent.py) chooses when to [inspect pixels](vis2state/measurement_contracts.py), [run code](vis2state/executor.py), submit an option letter or abstain. All four benchmarks use the [same prompt](vis2state/prompts/vis2state.txt).

## Quick start

Use Python 3.11 or 3.12 on Linux or macOS. VisualPuzzles and the test suite require the `parquet` extra.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[parquet]'
vis2state demo
python -m unittest discover -s tests
```

The [offline demo](vis2state/demo.py) reads a pixel from a red square, runs `solve(state)` and prints `Answer: A`. It needs no dataset or API key.

## Benchmarks

Download the linked revisions separately. Point `--source` at the directory containing the listed files. Use regular files with the full contents, including any Git LFS objects.

| Dataset | Questions | Source directory and required files |
| --- | ---: | --- |
| [AlgoPuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/AlgoPuzzleVQA) | 1,800 | `AlgoPuzzleVQA/` with `data/*.json` and `data/images/` |
| [VisualPuzzles](https://huggingface.co/datasets/neulab/VisualPuzzles/tree/e6bc28fb1adcd27f25476b917e8c35c67b64027b/data) | 1,168 | Dataset root with `data/train-00000-of-00001.parquet` |
| [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic/tree/3e483f8cca0bc766ecc5f70299f2b8a34b5035ca) | 1,000 | Dataset root with `data.jsonl` and `images.zip` |
| [PuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/PuzzleVQA) | 2,000 | `PuzzleVQA/` with `data/*.json` and images at their paths relative to `data/` |

## Evaluation

### Prepare

This example assumes LLM-PuzzleTest is checked out next to this repository.

```bash
DATASET=AlgoPuzzleVQA
SOURCE="../LLM-PuzzleTest/$DATASET"
INPUT="data/$DATASET"
RUN="runs/$DATASET"

vis2state prepare --dataset "$DATASET" --source "$SOURCE" --output "$INPUT"
vis2state run --data "$INPUT/public.json" --all --dry-run
```

[Preparation](vis2state/harness/prepare.py) checks IDs, ordering, options, categories and labels. It writes questions and images separately from `gold.json`. The dry run checks each image and builds the first model request offline.

### Run

Live evaluation requires Linux. Set `API_KEY` in the environment for a Volcengine Ark account with access to `deepseek-v4-1-flash-260910`. Requests send the question, images and interaction history to the provider and incur charges.

Run in an isolated environment without sensitive files. Restrict network access to the model endpoint. The executor runs model-generated Python in a subprocess. Its syntax checks and resource limits alone cannot contain hostile code.

```bash
vis2state run --data "$INPUT/public.json" --all --live --output "$RUN"
```

- Use a fresh output directory per run. The harness saves submissions, status and checksums. Tool traces stay in memory.
- For one question, replace `--all` with `--sample-id ID` from `public.json`.
- After a transport failure, add `--resume` to verify completed submissions and retry the interrupted question. Retries may incur charges. Resume and score with the same code revision, inputs and settings.

### Score

```bash
vis2state score --data "$INPUT/public.json" --gold "$INPUT/gold.json" \
  --run "$RUN" --output "$RUN/score.json"
```

The [scorer](vis2state/harness/score.py) reports overall and per-category accuracy and the number of randomly completed answers. Add `--test-cohort` for a single question. To score external predictions, replace `--run "$RUN"` with `--submissions PATH` and supply a JSON array in `public.json` order. Each prediction needs `id`, `status` set to `received` and `content` set to one uppercase option letter.

## Evaluation settings

- **Ordering.** AlgoPuzzleVQA uses seed `2026082802`. The other benchmarks follow their source order.
- **Budget.** The [model](vis2state/config.py) runs with thinking enabled, up to 22 calls and 1,800 seconds per question. A response truncated at 65,536 tokens consumes one call. The agent discards the partial output and can try again within budget.
- **Missing answers.** For each explicit `no_prediction` outcome, including timeouts, the scorer draws a displayed option uniformly. It uses `Random(0)` per dataset in ascending sample ID order. Missing, duplicate or invalid records stop scoring.

Hosted model responses and timeouts can vary between runs. The repository contains no benchmark data or saved predictions.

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
