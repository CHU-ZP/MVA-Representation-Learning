# Representation Learning Assignments

This repository contains a notebook-first collection of representation learning assignments. Each assignment keeps the experimental narrative in a Jupyter notebook, while reusable model definitions, training loops, evaluation utilities, and visualization helpers are factored into a small Python module in the same folder.

The goal is to keep the work easy to read as course material while still making the implementation structure clean enough for reuse and review.

## Repository Structure

| Folder | Assignment Goal | Main Notebook | Helper Module |
| --- | --- | --- | --- |
| `pytorch_intro_adversarial` | Learn PyTorch basics and study adversarial examples on MNIST | `IntroPytorch.ipynb`, `AdversarialExamples.ipynb` | `adversarial_utils.py` |
| `domain_adaptation` | Analyze and reduce domain shift between digit datasets | `DomainAdaptation.ipynb` | `domain_adaptation_utils.py` |
| `rotation_prediction` | Learn image representations through self-supervised rotation prediction | `RotationPrediction.ipynb` | `rotation_utils.py` |
| `contrastive_learning` | Train and evaluate SimCLR-style contrastive representations | `ContrastiveLearning.ipynb` | `contrastive_utils.py` |
| `vision_transformer` | Implement a Vision Transformer from core building blocks | `VisionTransformer.ipynb` | `vit_utils.py` |
| `masked_autoencoder` | Pretrain a ViT encoder with masked image reconstruction | `MaskedAutoencoder.ipynb` | `mae_utils.py` |
| `medmnist_interpretability` | Train medical image classifiers and interpret their predictions | `MedMNISTInterpretability.ipynb` | `medmnist_utils.py` |

## Assignment Overview

### PyTorch and Adversarial Examples

**Objective.** Build a basic PyTorch workflow for MNIST classification, then study how small input perturbations can change a neural network's prediction.

**Core ideas.**

- Fully connected neural networks for image classification
- Cross-entropy training and model selection
- Targeted adversarial optimization with constrained perturbations
- Fast Gradient Sign Method (FGSM)
- Transferability of adversarial examples across architectures

**Implementation.** The notebook contains the experiment flow, while `adversarial_utils.py` defines the fully connected network, training/evaluation functions, adversarial attack helpers, and plotting utilities.

### Domain Adaptation

**Objective.** Compare MNIST, USPS, and SVHN as source and target domains, then test whether a linear domain adaptation method can reduce the gap.

**Core ideas.**

- Domain shift and covariate shift
- UMAP and t-SNE visualization of dataset geometry
- Principal component subspaces
- Subspace Alignment (SA)
- Source-only baselines versus adapted target performance
- Negative transfer when domains are too different

**Implementation.** `domain_adaptation_utils.py` contains the Subspace Alignment routine and baseline evaluation utilities. The notebook focuses on dataset preparation, visualization, experiments, and interpretation.

### Self-Supervised Rotation Prediction

**Objective.** Learn visual features by predicting geometric transformations, then evaluate the learned representation on STL-10 classification.

**Core ideas.**

- Self-supervised pretext tasks
- Rotation prediction with labels `{0, 90, 180, 270}`
- AlexNet-style backbone
- Feature extraction and downstream classification
- Top-k accuracy for evaluating representation quality

**Implementation.** `rotation_utils.py` contains the model, preprocessing, accuracy, training, testing, and visualization functions. The notebook keeps the data loading, hyperparameters, and experimental discussion.

### Contrastive Learning

**Objective.** Train representations using SimCLR-style contrastive learning and evaluate them with a linear probe.

**Core ideas.**

- Two-view data augmentation
- Projection head versus representation backbone
- InfoNCE contrastive objective
- Linear probing with frozen features
- Comparison with ImageNet-pretrained representations

**Implementation.** `contrastive_utils.py` defines the contrastive transformations, SimCLR training class, feature extraction routine, and visualization helper. The notebook runs the pretraining and linear evaluation pipeline.

### Vision Transformer

**Objective.** Implement a Vision Transformer from low-level components and train it on CIFAR-10.

**Core ideas.**

- Patch embedding
- Positional embeddings and class token
- Multi-head self-attention
- Transformer encoder blocks
- MLP classification head
- Attention visualization

**Implementation.** `vit_utils.py` contains the ViT components: patch embedding, feed-forward block, attention block, transformer stack, full ViT model, metrics, and attention visualization.

### Masked Autoencoder

**Objective.** Pretrain a Vision Transformer encoder by reconstructing masked image patches, then transfer the encoder to CIFAR-10 classification.

**Core ideas.**

- Masked image modeling
- Patch shuffling and restoration indices
- Encoder-decoder reconstruction
- Self-supervised pretraining
- Fine-tuning versus linear probing

**Implementation.** `mae_utils.py` contains the MAE encoder, decoder, full MAE model, ViT classifier wrapper, patch shuffle logic, indexing utilities, and prediction metrics.

### MedMNIST Interpretability

**Objective.** Train classifiers on MedMNIST datasets and inspect their predictions with attribution and CAM-based interpretability methods.

**Core ideas.**

- Medical image classification
- Baseline CNN versus adaptive CNN and ResNet18
- Handling binary and multiclass MedMNIST tasks
- Integrated Gradients
- Grad-CAM
- Accuracy and macro-F1 comparison across datasets/models

**Implementation.** `medmnist_utils.py` contains notebook-facing model, data, training, evaluation, and attribution helpers. `medmnist_assignment.py` is a script-style experiment runner for larger reproducible MedMNIST experiments. Selected result summaries and figures are stored under `medmnist_interpretability/outputs/`.

## Design Notes

- The notebooks are the primary interface for reading the assignments.
- Helper modules keep complex functions out of the notebook main line.
- Large files are intentionally excluded from version control.
- Notebooks were cleaned before publication: execution counts, embedded outputs, local paths, and personal metadata were removed.

## Setup

Create a Python environment and install the main dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some notebooks download datasets through `torchvision`, `medmnist`, or helper download commands. Put manually downloaded datasets under a local `data/` directory when needed.

## Data and Artifacts

The following assets are not committed:

- Raw datasets such as STL-10 binary files
- Downloaded dataset folders
- Virtual environments
- Model checkpoints
- Generated caches

Small summaries and selected figures are kept when they help document results without making the repository heavy.
