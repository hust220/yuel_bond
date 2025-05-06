# YuelBond: Multimodal Bonds Reconstruction Towards Generative Molecular Design

## Environment Setup

installing all the necessary packages:

```shell
rdkit
biopython
pytorch
pytorch-lightning
scipy
scikit-learn
tqdm
wandb
```

## Usage

### Preprocess dataset

```shell
mkdir -p models logs trajectories
python preprocess_dataset.py datasets/geom_sanitized_train.pkl datasets/geom_sanitized_train_noise_0_2.pt --noise 0.2
```

### Training

```shell
python -W ignore train_yuel_bond.py --config configs/train_geom.yml
```

# Contact

If you have any questions, please contact me at jianopt@gmail.com
