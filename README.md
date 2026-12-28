# Vis2State

[Paper on arXiv](https://arxiv.org/abs/2611.07397) · [Citation](#citation)

Vis2State solves multiple-choice visual puzzles by turning observations into a JSON state. The model can inspect pixels, revise its state, and write Python that defines `solve(state)`. The solver sees only the supplied state. The model reads the result and submits one displayed option letter.

This repository contains the Vis2State method and its evaluation harness. Obtain the benchmarks separately. The release includes no questions from the benchmarks, images, labels, saved predictions, trajectories, or credentials.

## Try it offline

Use Python 3.11 or 3.12 on Linux or macOS. Install the `parquet` extra for VisualPuzzles and the full test suite.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[parquet]'
vis2state demo
python -m unittest discover -s tests
```

The demo generates a red square in memory. A scripted model asks for a pixel, builds a state, and runs a real solver in a child process. The final line should read `Submitted A · scripted actions · 0 API calls`. See [demo.py](vis2state/demo.py) for a small example of the [agent API](vis2state/agent.py).

## Reproduce the evaluation

### 1. Prepare a local benchmark

Follow the linked upstream revision for each benchmark. Point `--source` at the directory containing the listed paths. Use regular files with the actual image and Parquet contents. Keep the raw files outside the repository.

| Dataset | Questions | Source directory and required files |
| --- | ---: | --- |
| [AlgoPuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/AlgoPuzzleVQA) | 1,800 | `AlgoPuzzleVQA/` with `data/*.json` and `data/images/` |
| [VisualPuzzles](https://huggingface.co/datasets/neulab/VisualPuzzles/tree/e6bc28fb1adcd27f25476b917e8c35c67b64027b/data) | 1,168 | Dataset root with `data/train-00000-of-00001.parquet` |
| [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic/tree/3e483f8cca0bc766ecc5f70299f2b8a34b5035ca) | 1,000 | Dataset root with `data.jsonl` and `images.zip` |
| [PuzzleVQA](https://github.com/declare-lab/LLM-PuzzleTest/tree/9b3a074cca0cfe3f06ef57acae425992fe98a8fb/PuzzleVQA) | 2,000 | `PuzzleVQA/` with `data/*.json` and images at their paths relative to `data/` |

Set `SOURCE` to your local copy. Run the following commands once per dataset with a fresh output directory.

```bash
DATASET=AlgoPuzzleVQA
SOURCE="../LLM-PuzzleTest/$DATASET"
INPUT="data/$DATASET"
RUN="runs/$DATASET"

vis2state prepare --dataset "$DATASET" --source "$SOURCE" --output "$INPUT"
vis2state run --data "$INPUT/public.json" --all --dry-run
```

[Preparation](vis2state/harness/prepare.py) checks the full ordered set of IDs, categories, options and correct choices against an aggregate digest. It regenerates the original AlgoPuzzleVQA order with seed `2026082802`. VisualPuzzles and VisuLogic also have file checksums. Inference uses only `public.json` and its images. Keep `gold.json` for scoring. The dry run validates images and builds the initial model request for every question offline.

### 2. Run Vis2State

**Live runs incur API charges and execute model-generated Python.** Use an isolated Linux environment without sensitive files. Restrict network access to the model service. The [executor](vis2state/executor.py) checks Python syntax and permitted operations, strips inherited credentials from the solver environment, and limits resources. These checks alone cannot contain hostile code.

Supply `API_KEY` to the live process through your environment or secret manager. The CLI accepts no credential flag and reads no credentials file. The configured account must have access to `deepseek-v4-1-flash-260910` on Volcengine Ark. Each request sends the question, image and current reasoning context to the provider.

```bash
vis2state run --data "$INPUT/public.json" --all --live --output "$RUN"
```

For one question, replace `--all` with `--sample-id ID` from `public.json` and use a different output directory. The serial harness saves final submissions, status and integrity checks locally. It does not save model conversations or tool traces. If a transport error stops a run, inspect the error before adding `--resume` to the same command. Resuming verifies completed questions and can incur charges for a new attempt. It refuses to resume ambiguous attempts or a completed run.

### 3. Score the completed run

```bash
vis2state score --data "$INPUT/public.json" --gold "$INPUT/gold.json" \
  --run "$RUN" --output "$RUN/score.json"
```

The [scorer](vis2state/harness/score.py) reports accuracy, counts by category, and the number of uniformly sampled answers. A single-question run requires `--test-cohort` and produces a diagnostic score. For separately generated answers, `--submissions PATH` accepts the same ordered JSON array as `submissions.json`. Each valid answer has `id`, `status` set to `received`, and `content` containing one uppercase option letter.

## Protocol and reproducibility

- The [prompt](vis2state/prompts/vis2state.txt) and [five tools](vis2state/measurement_contracts.py) support cropping, pixel sampling, edge views, color extents and connected components. The solver returns feedback. Only an explicit final action submits an answer.
- [Settings](vis2state/config.py) allow 22 model calls and 1,800 seconds per question, thinking enabled, and 65,536 output tokens per request. A verified length stop consumes a call. The agent discards partial output and can continue within its remaining budget.
- Following the paper, the scorer samples one displayed choice uniformly for each explicit `no_prediction` terminal, including exhausted budgets and question deadlines. It uses Python `Random(0)` in ascending sample ID order within each dataset. Missing records, duplicates, invalid submissions and unresolved provider errors stop evaluation.
- This harness runs a fresh evaluation. Hosted model outputs, timing and the set of unanswered questions can change. Historical retry decisions and random draws are not replayed.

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
