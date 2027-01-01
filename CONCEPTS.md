# Concepts list

This file has three parts:

* **A. Learning concepts:** the ideas the tutorial teaches, in the order they appear, with the notebook part that covers each.
* **B. The concept banks:** the exact image concepts computed for PathMNIST and TissueMNIST.
* **C. Where to go next:** related ideas the notebook introduces but does not implement.

---

## A. Learning concepts

### Foundations
| # | Concept | One-line definition | Notebook |
|---|---|---|---|
| 1 | **Concept** | A human-meaningful attribute of the input (e.g. "high nuclear density") that is relevant to the label. | Part 1 |
| 2 | **Concept Bottleneck Model (CBM)** | A model $\hat y = f(g(x))$ whose intermediate layer $g(x)\in[0,1]^k$ is supervised to equal the concepts. | 1.1 |
| 3 | **Concept predictor $g$** | Network mapping an image to $k$ concept logits or probabilities. | 1.1, 3 |
| 4 | **Label predictor $f$** | Maps concepts to class logits; usually a linear layer. | 1.1, 3 |
| 5 | **Concept loss $\mathcal L_C$** | Mean binary cross-entropy between predicted and true concepts. | 1.1 |
| 6 | **Task loss $\mathcal L_Y$** | Cross-entropy between predicted and true class. | 1.1 |
| 7 | **Black-box baseline** | The same backbone trained directly $x\to y$; the accuracy reference. | Part 4 |

### Training regimes
| # | Concept | One-line definition | Notebook |
|---|---|---|---|
| 8 | **Independent CBM** | $g$ and $f$ trained separately; $f$ sees *true* concepts. | 1.2, 5 |
| 9 | **Sequential CBM** | $g$ trained first; $f$ trained on $g$'s *predicted* concepts. | 1.2, 5 |
| 10 | **Joint CBM** | $g,f$ trained together on $\mathcal L_Y + \lambda\mathcal L_C$. | 1.2, 5 |
| 11 | **Soft bottleneck** | Concepts passed as probabilities $\sigma(z)$. | 1.3 |
| 12 | **Hard bottleneck** | Concepts passed as $\{0,1\}$; trained with the straight-through estimator. | 1.3, 8 |
| 13 | **Straight-through estimator** | Forward uses the hard value, backward uses the sigmoid's gradient. | 1.3 |
| 14 | **$\lambda$ trade-off** | Concept-loss weight; moves a joint CBM between black box and sequential CBM. | Part 9 |

### Using and auditing a CBM
| # | Concept | One-line definition | Notebook |
|---|---|---|---|
| 15 | **Linear-head decomposition** | Each class logit $=\sum_j W_{mj}\hat c_j + b_m$; exact per-concept evidence. | 1.4, 5 |
| 16 | **Test-time intervention** | An expert overwrites predicted concepts with true values; accuracy should rise. | 1.5, 6 |
| 17 | **Intervention policy** | Which concepts to correct first (random, uncertainty-first, ...). | Part 6 |
| 18 | **Oracle head** | $f$ trained and tested on true concepts: the ceiling the vocabulary allows. | Parts 5, 7 |
| 19 | **Completeness $\eta$** | $(a_{\text{concept}} - a_r)/(a_{\text{black-box}} - a_r)$: how much of the black box the concepts explain. | 1.7, 7 |
| 20 | **Concept leakage** | Soft scores encode label information beyond the concept's truth value: $I(\hat c; y\mid c) > 0$. | 1.6, 8 |
| 21 | **Probe gain $\Delta_{\text{leak}}$** | Accuracy of a probe on $[c,\hat c]$ minus a probe on $c$ alone. | Part 8 |
| 22 | **Concept shift** | The same concept threshold means something different in another stain batch or site. | Parts 2, 5 |
| 23 | **Concept redundancy** | Correlated concepts share credit unpredictably in a linear head. | Parts 2, 5 |
| 24 | **Concept-preserving augmentation** | Only augment in ways that leave the concept labels true. | Part 3 |

### Beyond the vanilla CBM
| # | Concept | One-line definition | Notebook |
|---|---|---|---|
| 25 | **Concept Embedding Model (CEM)** | Each concept has a positive and a negative embedding, mixed by its probability; keeps interventions while closing the accuracy gap. | Part 10 |
| 26 | **RandInt** | Randomly replacing predicted concepts with true ones during training so the head trusts interventions. | Part 10 |
| 27 | **Concept Activation Vector (CAV)** | Unit normal of a linear classifier that separates concept vs. non-concept activations. | Parts 11, 12 |
| 28 | **Linear decodability** | Validation AUC of a CAV probe; whether a concept is linearly present in a layer. | Part 11 |
| 29 | **Post-hoc CBM (PCBM)** | Project frozen embeddings onto a CAV bank and fit a sparse linear head. | Part 11 |
| 30 | **Elastic-net head** | $\ell_1+\ell_2$-penalised linear head; sparse, readable weights. | Part 11 |
| 31 | **PCBM-h / residual pathway** | Residual on raw embeddings that recovers accuracy but explains nothing. | Part 11 |
| 32 | **Residual reliance** | Fraction of predictions the residual flips. | Part 11 |
| 33 | **Conceptual sensitivity $S_{C,m,l}$** | Directional derivative of a class logit along a CAV. | Part 12 |
| 34 | **TCAV score** | Fraction of a class's inputs with positive conceptual sensitivity. | Part 12 |
| 35 | **Random-CAV null & corrected $t$-test** | Statistical test separating real concept sensitivity from noise. | Part 12 |
| 36 | **Sensitivity vs. reliance** | TCAV shows local gradient alignment, not that removing the concept changes the decision. | Part 12 |

### Image-measurement concepts
| # | Concept | One-line definition | Notebook |
|---|---|---|---|
| 37 | **Beer–Lambert law / optical density** | $\mathrm{OD} = -\log_{10}(I/I_0)$, linear in stain amounts. | 2.1 |
| 38 | **Colour deconvolution** | Solve $a = \mathrm{OD}\,M^{-1}$ for hematoxylin/eosin amounts (Ruifrok & Johnston). | 2.1 |
| 39 | **Median binarisation** | $c_j = \mathbb 1[s_j > \mathrm{median}_{\text{train}}(s_j)]$. | 2.2 |
| 40 | **Image second moments** | Intensity-weighted covariance; its eigenvalues give size and elongation. | 13.1 |

---

## B. The concept banks

All scores $s_j(x)$ are computed on the GPU from raw pixels, then binarised at the **training-set median**.

### PathMNIST (RGB H&E, 9 tissue classes): 12 concepts

Notation: $H, E$ are per-pixel hematoxylin and eosin amounts from colour deconvolution; $g$ is the grey level; $\tau_H, \tau_E$ are the 75th percentiles of $H$ and $E$ over training pixels.

| Concept | Score $s_j(x)$ | What it is a proxy for |
|---|---|---|
| `hematoxylin_mean` | $\overline{H}$ | Nuclear stain amount |
| `eosin_mean` | $\overline{E}$ | Cytoplasm / stroma / muscle stain amount |
| `he_ratio` | $\overline{H}/(\overline{H}+\overline{E})$ | Purple- vs pink-dominant tissue |
| `nuclear_area` | fraction of pixels with $H>\tau_H$ | Nuclear area |
| `eosin_area` | fraction of pixels with $E>\tau_E$ | Eosinophilic area |
| `nuclei_count` | number of $5\times5$ local maxima of $H$ above $\tau_H$ | Cellularity |
| `white_area` | fraction of pixels with all RGB $>0.85$ | Fat, lumen, mucus, glass |
| `optical_density` | mean of summed RGB optical density | Overall darkness / thickness |
| `saturation` | mean $(\max_c - \min_c)/\max_c$ | Staining intensity |
| `intensity_std` | std of $g$ | Heterogeneity |
| `edge_density` | mean Sobel magnitude of $g$ | Amount of boundaries |
| `fine_texture` | mean $\lvert\nabla^2 g\rvert$ | Granular, high-frequency texture |

### TissueMNIST (grayscale kidney cortex cells, 8 cell types): 10 concepts

Notation: $I$ is intensity in $[0,1]$; $\tau$ is the 60th percentile of training pixels; $w=\max(I-\tau,0)$ normalised; $\lambda_1\ge\lambda_2$ are eigenvalues of the $w$-weighted coordinate covariance.

| Concept | Score $s_j(x)$ | What it is a proxy for |
|---|---|---|
| `mean_intensity` | $\overline{I}$ | Overall signal |
| `intensity_std` | std of $I$ | Contrast |
| `foreground_area` | fraction of pixels with $I>\tau$ | Object area |
| `peak_intensity` | 99th percentile of $I$ | Brightest structures |
| `center_surround` | mean $I$ in central disc / mean outside | Compact centred object vs diffuse |
| `object_size` | $\sqrt{\lambda_1+\lambda_2}$ | Radius of gyration |
| `elongation` | $\lambda_1/\lambda_2$ (clipped at 20) | Round vs elongated |
| `edge_density` | mean Sobel magnitude | Boundary content |
| `fine_texture` | mean $\lvert\nabla^2 I\rvert$ | Granularity |
| `bright_spots` | number of $3\times3$ local maxima above the 90th percentile | Punctate structures |

> These are **measurable proxy concepts**, not expert annotations. They make CBM mechanics transparent because the true concept vector is known for every image. Clinical CBMs need concepts defined and labelled by experts.

---

## C. Where to go next (not implemented in the notebook)

| Concept | Why it matters | Starting point |
|---|---|---|
| **Label-free CBM** | Build the concept layer from text concepts scored by a vision-language model, with no concept labels. | Oikarinen et al., ICLR 2023 (Exercise 7) |
| **Concept leakage metrics** | Formal leakage scores beyond probe gain. | Havasi et al., NeurIPS 2022 |
| **Sparse autoencoders (SAEs)** | Learn an overcomplete, sparse dictionary of features from a model's activations; candidate concepts no one named. | Exercise 8 |
| **Activation patching / ablation** | Causal tests: replace or remove an internal feature and measure the change in output. | Mechanistic-interpretability literature |
| **Stain normalisation** | Reduces concept shift across sites. | Macenko et al. 2009; Reinhard et al. 2001 (Exercise 2) |
| **Spectral unmixing** | The many-band generalisation of colour deconvolution, used in hyperspectral microscopy. | Section 2.1 notes |
