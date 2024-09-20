 # Major-Minor-wds
[![Python 3.11](https://img.shields.io/badge/python-3.11.6-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/endpoint?url=https://python-poetry.org/badge/v0.json)](https://python-poetry.org/)

## Getting started

Install python version 3.11.6.

Clone the project and install all its dependencies using poetry.

```bash
poetry install
```

## Recreating the training

The main entry point for starting the training is the scripts/training/train.py file.
Different arguments can be passed to specify for which model and scenario should be
training. Run the following for more information.

```bash
python scripts/training/train.py --help
```

## Evaluating the results of training

The main entry point for evaluation is the scripts/eval/eval.py file.
