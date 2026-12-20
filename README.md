# Universal Perturbations and Image Classifier Robustness

A single perturbation can affect many images. This CIFAR-100 study asks how consistently a classifier changes its decision when the same bounded input change is applied across examples.

## Explore the experiment

- [Course brief](docs/RSAI_A1.pdf) describes the evaluation task.
- [Experiment code](uap.py) contains data loading, model normalization, evaluation and plots. Some comments from the original starter file remain.
- The main block configures `DATA_DIR`, `MODEL_DIR` and `RESULTS_DIR`. Replace the cluster defaults with writable local paths.

## Local evaluation

Use `uv sync` with the checked-in lockfile. Review the expected pretrained model source before running `uv run python uap.py` in a controlled local environment.

Report clean accuracy, accuracy after perturbation and the fraction of changed predictions separately. A changed prediction can also correct an originally wrong answer. Reserve held-out images for reporting.
