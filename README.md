# Concept Bottleneck Models, inside and out

A hands-on, from-scratch PyTorch tutorial on **Concept Bottleneck Models (CBMs)** and related concept-based interpretability methods, using two histology and microscopy datasets from **MedMNIST**:

* **PathMNIST:** colorectal cancer H&E tissue patches, 9 classes
* **TissueMNIST:** kidney cortex cells, 8 cell types, grayscale

The notebook explains the maths in Markdown cells next to the code. It shows a CBM working, then breaks it on purpose, so you see both what the method can do and where it fails.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-github-username>/<your-repo-name>/blob/main/CBM_Tutorial_MedMNIST.ipynb)

> Replace `<your-github-username>/<your-repo-name>` in the badge link (here and at the top of the notebook) after you push.

---

## What you will learn

| Part | Topic |
|---|---|
| 1 | The CBM factorisation $x \to \hat c \to \hat y$; independent, sequential and joint training; soft vs hard bottlenecks; interventions; leakage; completeness |
| 2 | Building a **physically grounded concept bank** from H&E colour deconvolution (Beer–Lambert law) and image measurements |
| 3 | Reusable model and training code |
| 4 | A black-box baseline |
| 5 | Independent, sequential and joint CBMs, and how to read the linear head |
| 6 | Test-time **interventions** (random vs uncertainty-first) |
| 7 | **Completeness**: is the concept vocabulary enough? |
| 8 | **Leakage**: watching soft concepts carry label information beyond the concepts |
| 9 | The accuracy/interpretability trade-off ($\lambda$ sweep) |
| 10 | **Concept Embedding Models** (CEM) with RandInt |
| 11 | **Post-hoc CBMs** from concept activation vectors, and the residual-pathway problem |
| 12 | **TCAV** with random-CAV baselines and corrected significance tests |
| 13 | The full pipeline on **TissueMNIST** with shape concepts from image moments |
| 14 | A pitfalls checklist and 8 exercises |

See [`CONCEPTS.md`](CONCEPTS.md) for a list of 40 concepts in learning order and the exact definitions of both concept banks.

### A note on the concepts

MedMNIST provides class labels, not concept annotations. This tutorial therefore uses **measurable proxy concepts**: quantities computed directly from pixels, such as hematoxylin optical density, nuclear area fraction and object elongation. The ground-truth concept vector is then known for every image, which keeps every CBM mechanism visible and testable. Real clinical CBMs rely on concepts labelled by experts, which are noisier and harder to predict.

---

## Quick start

### Option 1: Google Colab (recommended)
1. Open the notebook with the badge above, or upload `CBM_Tutorial_MedMNIST.ipynb` to Colab.
2. **Runtime → Change runtime type → GPU** (a T4 is enough).
3. **Runtime → Run all.** The first cell installs `medmnist`; datasets download automatically to `./data`.

A full run takes roughly **40–70 minutes on a T4**. For a quick look, set `CFG["max_train"] = 30_000` or lower the epochs.

### Option 2: Local
```bash
git clone https://github.com/<your-github-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab CBM_Tutorial_MedMNIST.ipynb
```
Without a GPU, set `QUICK = True` in the configuration cell. It subsamples the data and trains for one epoch (about 1–2 minutes on a laptop CPU). That checks the code runs, but the numbers are not meaningful.

### Configuration
All settings are in one `CFG` dictionary near the top of the notebook:

| Key | Default | Meaning |
|---|---|---|
| `path_size` | 64 | PathMNIST resolution (28 / 64 / 128 / 224) |
| `tissue_size` | 28 | TissueMNIST resolution |
| `max_train`, `max_eval` | `None` | Subsample sizes for speed |
| `epochs` / `epochs_sweep` | 8 / 4 | CNN epochs for main models / sweeps |
| `tcav_runs` | 10 | Repetitions for TCAV significance tests |

---

## Repository structure
```
.
├── CBM_Tutorial_MedMNIST.ipynb   # the tutorial
├── CONCEPTS.md                   # learning concepts + concept-bank definitions
├── README.md
├── requirements.txt
├── LICENSE                       # MIT (code)
├── LICENSE-CONTENT.md            # CC BY 4.0 (text, equations, figures)
└── .gitignore                    # excludes ./data (datasets are downloaded, not redistributed)
```

---

## Datasets and their licences

| Dataset | Source | Licence |
|---|---|---|
| PathMNIST | NCT-CRC-HE-100K (train/val) and CRC-VAL-HE-7K (test, a different centre), Kather et al. 2019 | CC BY 4.0 (per MedMNIST) |
| TissueMNIST | BBBC051, Broad Bioimage Benchmark Collection; Woloshuk et al. 2021 | CC BY 4.0 (per MedMNIST) |

The datasets are **downloaded at runtime by the `medmnist` package and are not redistributed** in this repository. If you publish results that use them, cite MedMNIST and the original sources below.

---

## Credits and references

### Datasets
* Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
* Yang, J., Shi, R., & Ni, B. (2021). MedMNIST Classification Decathlon: A lightweight AutoML benchmark for medical image analysis. *IEEE ISBI*.
* Kather, J. N., et al. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. *PLOS Medicine*, 16(1), e1002730.
* Woloshuk, A., et al. (2021). In situ classification of cell types in human kidney tissue using 3D nuclear staining. *Cytometry Part A*, 99(7), 707–721.
* Ljosa, V., Sokolnicki, K. L., & Carpenter, A. E. (2012). Annotated high-throughput microscopy image sets for validation. *Nature Methods*, 9, 637.

### Methods implemented
* Koh, P. W., et al. (2020). Concept Bottleneck Models. *ICML*.
* Kim, B., et al. (2018). Interpretability beyond feature attribution: Testing with Concept Activation Vectors (TCAV). *ICML*.
* Yuksekgonul, M., Wang, M., & Zou, J. (2023). Post-hoc Concept Bottleneck Models. *ICLR*.
* Espinosa Zarlenga, M., et al. (2022). Concept Embedding Models: Beyond the accuracy-explainability trade-off. *NeurIPS*.
* Yeh, C.-K., et al. (2020). On completeness-aware concept-based explanations in deep neural networks. *NeurIPS*.
* Mahinpei, A., et al. (2021). Promises and pitfalls of black-box concept learning models. arXiv:2106.13314.
* Margeloiu, A., et al. (2021). Do concept bottleneck models learn as intended? arXiv:2105.04289.
* Havasi, M., Parbhoo, S., & Doshi-Velez, F. (2022). Addressing leakage in concept bottleneck models. *NeurIPS*.
* Nicolson, A., Schut, L., Noble, J. A., & Gal, Y. (2024). Explaining explainability: Recommendations for effective use of concept activation vectors. arXiv:2404.03713.
* Oikarinen, T., et al. (2023). Label-free Concept Bottleneck Models. *ICLR*.
* Ruifrok, A. C., & Johnston, D. A. (2001). Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology*, 23(4), 291–299.

### Software
PyTorch, scikit-learn, NumPy, SciPy, pandas, Matplotlib and the `medmnist` package. Each is used under its own open-source licence (BSD-style / Apache-2.0 / PSF-based).

### Acknowledgements
Tutorial written by RokunuzJahan Rudro, with drafting and code assistance from Claude Code (Anthropic).

---

## Licence

* **Code** (notebook code cells and any scripts): [MIT License](LICENSE).
* **Written content** (explanations, equations, figures, `README.md`, `CONCEPTS.md`): [CC BY 4.0](LICENSE-CONTENT.md).
* **Data:** not included; PathMNIST and TissueMNIST remain under CC BY 4.0 from their providers.

### How to cite this tutorial
```bibtex
@misc{cbm_medmnist_tutorial_2026,
  author       = {RokunuzJahan Rudro},
  title        = {Concept Bottleneck Models, inside and out: a tutorial on PathMNIST and TissueMNIST},
  year         = {2026},
  howpublished = {\url{https://github.com/<your-github-username>/<your-repo-name>}},
  note         = {Code: MIT; text: CC BY 4.0}
}
```

---

## Disclaimer

This repository is for **education and research only**. The models are not validated for clinical use and must not be used to make diagnostic or treatment decisions.
