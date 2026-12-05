# TextBridgeGNN

Implementation of **"TextBridgeGNN"**.

## Requirements

Python 3.9, CUDA 11.3:

```bash
pip install -r requirements.txt
```

## Data

Download the `data/` folder from the [shared folder](https://pan.baidu.com/s/1BF9T0c_pi6m4AhQ946t-VA) (access code `1667`) into the repository root. It contains everything needed to train and evaluate — no text-encoder download required.

| Dataset | Domains |
|---|---|
| `amazon_ATCCEHMS_1020_1years360_core10` | 8 |
| `amazon_3_book_beauty_clothing_6month360_core20` | 3 |

To rebuild everything from raw data instead, see `datapre.py`.

## Training & Evaluation

```bash
# TextBridgeGNN
python mdr.py --model txbrgnn --dataset amazon_ATCCEHMS_1020_1years360_core10

# Baseline
python mdr.py --model lgn --dataset amazon_ATCCEHMS_1020_1years360_core10

# Cross-domain transfer: pre-train -> zero-shot -> fine-tune
python cdr.py --model txbrgnn --dataset amazon_3_book_beauty_clothing_6month360_core20 --target d2
```

Models: `txbrgnn` (TextBridgeGNN), `edda`, `lgn`. Evaluation ranks each positive against 100 sampled negatives.

## Acknowledgements

- [LibMTL](https://github.com/median-research-group/LibMTL)
- EDDA (Ning et al., CIKM 2023, arXiv:2308.05508)

