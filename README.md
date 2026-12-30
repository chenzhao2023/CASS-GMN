# CASS-GMN

Source code for the paper **Coverage-Aware Semi-Supervised Graph Matching for Coronary Artery Semantic Labeling**

This repository contains the ICA implementation of the coverage-aware
semi-supervised graph matching network (CASS-GMN). It labels left coronary
artery segments in invasive coronary angiography (ICA) as LMA, LAD, LCX, D or OM.

## Dataset

```text
features.pkl
└── cases
    ├── case_001    networkx.Graph
    ├── case_002    networkx.Graph
    └── ...
```

Each node represents a vessel segment. Edges connect adjacent segments.
Use integer node IDs and a common feature order across cases.

| Field | Contents |
| --- | --- |
| Graph `patient_id` | Shared identifier for all graphs from one patient. |
| Graph `view_category` | Projection view (AP, LAO or RAO combined with CRA or CAU). |
| Graph `feature_names` | Dictionary of ordered column names for `geo`, `cl` and `cnn`. |
| Node `geo` | Geometric and radiomic descriptors including a positive `scalars.centerline_length_px` value. |
| Node `geo_valid` | Boolean mask with the same shape as `geo`. |
| Node `cl` | Relative centerline coordinates of shape `(length, channels)`. |
| Node `cnn` | Image features from a frozen ResNet-18 of shape `(length, channels)`. |
| Node `vessel_class` | Branch label for labeled training, validation and test cases. |

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Paths, split settings and training parameters |
| `datasets/protocol.py` | Patient splits, feature normalization and reference selection |
| `datasets/association_graph.py`, `datasets/pairs.py` | Candidate matches and pair sampling |
| `core/feature_encoder.py` | Segment feature encoding |
| `core/backbones.py`, `core/model.py` | Graph matching and edge attention |
| `core/probabilities.py` | Class probabilities across reference graphs |
| `losses.py` | Supervised and cross-reference consistency losses |
| `evaluation.py`, `metrics.py` | Segment predictions and classification metrics |
| `train.py` | Training, validation and testing |

## Usage

Run from the project root.

```sh
python -m pip install -r requirements.txt
python train.py --features /path/to/features.pkl --fold 0 --ratio 0.1
```
