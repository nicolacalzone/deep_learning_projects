% deep_learning_projects

This repository is a personal collection of small-to-medium deep learning experiments, examples and competition starters organized by topic (CNNs, RNNs, VAEs/GANs, transformers, and a few experimental projects). Each top-level folder contains one or more standalone Python scripts intended for learning, experimentation and quick prototyping.

## Repository layout

- `cnn/` - Convolutional neural network examples and helpers (MNIST experiments, classification, segmentation helpers, bounding box utils).
- `competitions/` - Various DL competitions from Deep Learning course at University. All the competitions in the folder passed the minimum baseline and most of them won the competitions.
- `flow_matching/` - Projects related to flow matching and conditional models.
- `fully-connected/` - Beginning network experiments (MNIST, PCA, SGD demos, simple RL example).
- `rnn/` - Recurrent neural network examples (sequence classification, taggers, lemmatizers, CTC examples).
- `tacotron/` - Tacotron-style TTS examples.
- `transformers/` - Transformer-based examples (tagger, sentiment analysis).
- `vae - gan/` - Variational Autoencoder and GAN examples (VAE, DCGAN, vanilla GAN).
- "Outsider" files:
	- `torch_dataset.py` - small dataset utilities useful for almost all the rest of the code.

> Note: some folders contain other utilities (e.g. `bbox_utils.py`).

## Quick start

1. Install: 
    -   Python 3.11, 
    -   PyTorch 2.6.0, 
    -   Python Image Models 1.0.14, 
    -   HF Transformers 4.48.1, 
    -   Gymnasium 1.0.0
2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install the libraries you'll need::

```bash
python3 -m pip install --user --no-cache-dir --extra-index-url=https://download.pytorch.org/whl/cu118 npfl138
```

Once installed, to update:
```bash
python3 -m pip install --user --upgrade npfl138
```

## Running examples

Most files are standalone Python scripts. To run an example, invoke Python on the script path. For example:

```bash
python cnn/mnist_cnn.py
# OR
python transformers/sentiment_analysis.py
```


## Contributing

If you want to edit something:
1. Fork the repo and create a feature branch.
2. Add or update the script and include usage notes at the top of the file.
3. Open a pull request with a short description of the changes.

If you add scripts that require extra dependencies, please add a small `requirements-<folder>.txt` or update the README to document them.

## Contact / notes

This collection was intended for learning and experimentation, enjoy :) 

