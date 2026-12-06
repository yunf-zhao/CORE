
# CORE

This repository is the official implementation of "[CORE: In-Context Reconstruction for Unified Tabular Anomaly Detection](https://arxiv.org/pdf/2607.27615)", accepted by AAAI 2027.
<img width="1078" height="403" alt="pipeline" src="https://github.com/user-attachments/assets/1537a845-506b-4c8f-a936-54902e235241" />
# Setup

```bash
conda create -n core python=3.8 -y
conda activate core

pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

pip install numpy==1.24.4 scipy==1.10.1
pip install pandas

pip install --no-index torch-scatter -f https://pytorch-geometric.com/whl/torch-2.1.2+cu121.html
pip install --no-index torch-sparse -f https://pytorch-geometric.com/whl/torch-2.1.2+cu121.html
pip install --no-index torch-cluster -f https://pytorch-geometric.com/whl/torch-2.1.2+cu121.html
pip install --no-index torch-spline-conv -f https://pytorch-geometric.com/whl/torch-2.1.2+cu121.html
pip install torch-geometric==2.3.1
```

# Usage

The datasets are provided in the `Tabular_Data` directory.

To run CORE, simply execute the following command from the root directory of this repository:

```bash
python run.py
```

# Cite

If you compare with, build on, or use aspects of this work, please cite the following:

```bibtex
@inproceedings{zhao2027core,
  title={CORE: In-Context Reconstruction for Unified Tabular Anomaly Detection},
  author={Zhao, Yunfeng and Chen, Qingfeng and Tan, Yue and Li, Shiyuan and Wang, Yili and Liu, Yixin and Pan, Shirui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
