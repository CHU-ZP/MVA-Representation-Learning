# Representation Learning Assignments

This repository contains a set of Jupyter notebook assignments for a representation learning course. The notebooks are organized by practical session and keep the original notebook-first workflow: explanations, code, experiments, and written answers live together.

## Contents

| Folder | Topic | Main notebook | Helper module |
| --- | --- | --- | --- |
| `pytorch_intro_adversarial` | PyTorch introduction and adversarial examples | `IntroPytorch.ipynb`, `AdversarialExamples.ipynb` | `adversarial_utils.py` |
| `domain_adaptation` | Domain adaptation with MNIST, USPS, and SVHN | `DomainAdaptation.ipynb` | `domain_adaptation_utils.py` |
| `rotation_prediction` | Self-supervised rotation prediction on STL-10 | `RotationPrediction.ipynb` | `rotation_utils.py` |
| `contrastive_learning` | Contrastive learning and SimCLR-style pretraining | `ContrastiveLearning.ipynb` | `contrastive_utils.py` |
| `vision_transformer` | Vision Transformer implementation | `VisionTransformer.ipynb` | `vit_utils.py` |
| `masked_autoencoder` | Masked Autoencoder pretraining with ViT | `MaskedAutoencoder.ipynb` | `mae_utils.py` |
| `medmnist_interpretability` | MedMNIST classification and interpretability | `MedMNISTInterpretability.ipynb` | `medmnist_utils.py` |

## Repository Layout

Each assignment keeps a notebook-first workflow, with reusable model and training code factored into a small helper module in the same folder. For example, `vision_transformer/VisionTransformer.ipynb` imports the ViT components from `vision_transformer/vit_utils.py`, and `masked_autoencoder/MaskedAutoencoder.ipynb` imports the MAE components from `masked_autoencoder/mae_utils.py`.

`medmnist_interpretability` also includes `medmnist_assignment.py`, a script-style experiment runner used by the MedMNIST notebook for the larger interpretability experiments.

Large local assets are intentionally not committed:

- STL-10 binary files
- downloaded datasets
- virtual environments
- model checkpoints
- generated caches

The small result summary and selected MedMNIST figures are kept under `medmnist_interpretability/outputs/`.

## Setup

Create a Python environment and install the main dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some notebooks download datasets through `torchvision`, `medmnist`, or helper download commands. Put manually downloaded datasets under a local `data/` directory when needed.

## Notes

The notebooks have been cleaned for public sharing: execution metadata, embedded outputs, local paths, and personal identifiers were removed. Re-run notebooks locally to regenerate outputs.
