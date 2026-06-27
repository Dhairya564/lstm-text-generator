# Shakespeare LSTM Text Generator

This project is a character-level text generator trained on Shakespeare's works using a Keras LSTM model.

## Overview

- `shakespeare.txt` contains the dataset used for training.
- `dataset.py` downloads the text from Project Gutenberg.
- `lstm_text_gen.py` rebuilds the model, loads pretrained weights, and generates text from seed phrases.
- `model_config.json` stores the saved model architecture.
- `model_weights.weights.h5` contains the learned weights.
- `vocab.json` contains the character vocabulary mapping.

## Training

The model was trained on Google Colab using TensorFlow / Keras.

Training setup:
- Sequence length: `100`
- Embedding size: `64`
- Two LSTM layers with `128` units each
- Dropout: `0.2`
- Output activation: `softmax`
- Loss: `categorical_crossentropy`
- Optimizer: `adam`

## Usage

1. Install dependencies:

```bash
pip install tensorflow numpy
```

2. Generate text with the pretrained model:

```bash
python lstm_text_gen.py
```

This script:
- loads `vocab.json`
- rebuilds the model architecture
- loads weights from `model_weights.weights.h5`
- generates text for sample seed phrases
- saves the output to `results.txt`

## Notes

- `dataset.py` downloads the Shakespeare dataset from Project Gutenberg.
- The model weights were trained on Colab and saved locally in this repository.
- If you want to retrain, first prepare the dataset and then train the model in a Colab notebook or local environment.

## Files

- `shakespeare.txt` - raw training corpus
- `dataset.py` - downloader script for the dataset
- `lstm_text_gen.py` - generation script using the pretrained model
- `model_config.json` - model architecture config
- `model_weights.weights.h5` - pretrained weights
- `vocab.json` - vocabulary mapping
- `results.txt` - generated output file (created by running `lstm_text_gen.py`)
