# Demo for Question 1 Solution

This repository contains a PyTorch implementation for the solution proposed in Question 1. It includes scripts for training, fine-tuning, evaluation, and visualization of the results.

## Notebook and Model
https://drive.google.com/drive/folders/13msim2-rQeZlog1Ssb9HQ1I95Hh96_SH?usp=drive_link

## Repository Structure

- `train_base.py` - Script to train the base model.
- `finetune_novel.py` - Script to fine-tune the model on novel classes.
- `evaluate.py` - Script to evaluate model performance on different data splits (`base`, `novel`, or `all`).
- `visualize.py` - Script to visualize results and model predictions.
- `config/` - Configuration files and hyperparameters.
- `data/` - Dataset files or data loading utilities.
- `models/` - Model definitions.

## Getting Started

### Requirements
`pip install -r requirements.txt`

## Train base
`python train_base.py`

## Fine-tune novel
`python finetune_novel.py`

## Evaluate
Evaluate on base classes:
`python evaluate.py --split base`  
Evaluate on base classes:
`python evaluate.py --split novel`  
Evaluate on base classes:
`python evaluate.py --split all`  

## Visualize
`python visualize.py`

## Techinical Report
For detailed information about the model design, training strategy, performance metrics, and result visualization, please refer to the report.pdf included in this repository.

