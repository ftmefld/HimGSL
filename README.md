# HimGSL: Hierarchical Intra-Molecular Representation and Inter-Molecular Graph Structure Learning for Molecular Property Prediction

HimGSL is a molecular property prediction framework combining inter-molecular graph structure learning, hierarchical intra-molecular graph encoding, and molecular descriptors through gated bilinear fusion. Both transductive and inductive settings are supported.

## Requirements

Reference environment: Python 3.11.5, PyTorch 2.3.1+cu121, CUDA 12.1, cuDNN 8.9.7, and NVIDIA driver 546.30. Pinned package versions are provided in `requirements.txt`.

```bash
conda create -n himgsl python=3.11.5 -y
conda activate himgsl
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Datasets

Experiments use eight MoleculeNet benchmarks with 80:10:10 scaffold splits, split seeds 0, 42, 88, 100, and 123, and training seed 42. Performance is reported as mean ± sample standard deviation of ROC-AUC (classification) or RMSE (regression).

## Training


**Transductive classification**

```bash
python traincls.py --dataset clintox --seed 42 --split_seed 42 \
  --des_data_file clintox_3d_rdkit_features.txt \
  --pretrained_gcnsa /path/to/gcnsa.pth \
  --pretrained_hgnn /path/to/hgnn.pth
```

**Transductive regression**

```bash
python trainreg.py --dataset esol --seed 42 --split_seed 42 \
  --des_data_file esol_3d_rdkit_features.txt \
  --pretrained_gcnsa /path/to/gcnsa.pth \
  --pretrained_hgnn /path/to/hgnn.pth
```

**Inductive setting**

```bash
python train_fusion_v2.py --dataset bace --train_seed 42 --split_seed 42 \
  --prep_mode repaired --desc_file /path/to/bace_3d_rdkit_features.txt \
  --pretrained_gcnsa /path/to/gcnsa_42.pth \
  --pretrained_hgnn /path/to/hgnn_42.pth
```

These commands illustrate the script interfaces. Use the archived experiment-specific hyperparameters to reproduce reported results.
