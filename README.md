**English** · [Русский](README.ru.md)

# Kryptonite ML Challenge 2026 · Finding recordings of the same speaker

Given one short recording, we looked for **ten other clips of the same speaker** across changes in microphone, noise and room acoustics. Our team, Kvadriceps, improved on the organizers’ baseline of **0.0779** and reached **0.8344** on the public leaderboard.

![Public scores by model family. The organizers’ baseline scored 0.0779, the best CAM++ submission reached 0.7473 and W2V-BERT reached 0.8344.](research/docs/assets/public-lb-score.svg)

## How to read the score

Each dot is a submission. Our [best result](research/docs/trails/current-public-submission-artifact.md) came from W2V-BERT. If eight of the ten returned clips feature the same speaker as the query, that row scores 0.8. The leaderboard averages this fraction across rows.

The organizers keep the speaker labels hidden. The [local validator](scripts/validate_submission.py) checks the file format, so a passing check alone cannot reproduce the leaderboard score.

## How much faster was CAM++?

In the [timing comparison](research/docs/assets/speed-comparison.svg), CAM++ with TensorRT was the fastest to produce a complete submission. It took **80.5 seconds** for the full test set, compared with **254.8 seconds** for the organizers’ baseline. Both runs started with the models already prepared.

The scores on the timing chart refer to the original submissions. In a [separate leaderboard check](research/docs/trails/2026-04-16-speed-family-tensorrt-comparison.md#public-lb-follow-up), the faster CAM++ run scored **0.7381** against the original **0.7473**.

[Final report · PDF, Russian](docs/kryptonite-tembr-final-report.pdf) · [Slides · PDF, Russian](docs/kryptonite-tembr-presentation.pdf) · [Experiment log](docs/experiment_log.md)

[Exploratory notebook](research/notebooks/eda.ipynb) · [Research notes](research/README.md)

## From a file list to a submission

The [input CSV](docs/model-task-contract.md) has one `filepath` per row. For example, if a row contains `test_public/clip.flac`, point `--data-root` at the directory containing `test_public/`.

The model converts each recording into a vector and searches for nearby vectors. The output `submission.csv` preserves the input order and adds a `neighbours` column. Each cell contains a comma-separated list of **row indices** from the input. The default is ten distinct indices, excluding the query itself. The system returns no speaker names.

## Run on challenge data

Use only recordings you have permission to process for speaker comparison. The competition audio is separate from the repository. Keep recordings, voice vectors and results private.

From the repository root, use Bash, uv, Docker and an NVIDIA GPU available to Docker. The default `w2v-trt` path needs a GPU compatible with the supplied TensorRT engine. Replace both paths with your local paths.

```bash
./run.sh --test-csv /path/to/data/test_public.csv --data-root /path/to/data
```

The [launcher](run.sh) fetches missing [model files](deployment/artifacts.toml), builds the image, runs the search and validates the output. Save any previous `submission.csv` before running. Intermediate files go to `data/submission_entrypoint/`.

| Option | When to use it |
| --- | --- |
| `--model campp-pt` | Run the alternative CAM++ model with PyTorch. |
| `--batch-size 96` | Reduce the number of clips per batch if GPU memory is tight. |
| `--top-k 10` | Set the number of neighbours per query. The competition accepts 10 to 999. |
| `--offline` | Use cached model files. Building the Docker image may still require network access. |

[Deployment notes](deployment/README.md) · [Tests](tests/)

**[Team Kvadriceps](https://github.com/gulldan/Kryptonite-ML-Challenge-2026/blob/e2c7bfbf28d24a7cb960a3a36691b4c750f83b74/TECHNICAL.ru.md#L182-L191)** — Maksim Kleshchenok, Rustam Sakhabutdinov, Roman Gromov and Aleksey Galiev.

[Original team notes · Russian](TECHNICAL.ru.md) include earlier batch sizes and deployment details. For current defaults, use `./run.sh --help`.
