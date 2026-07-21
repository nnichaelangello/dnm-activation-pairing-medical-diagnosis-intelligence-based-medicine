# Optimization of Dendritic Neuron Model Framework Through Activation Pairing for Multidomain Medical Diagnosis

[![Journal](https://img.shields.io/badge/Journal-Intelligence--Based%20Medicine-blue?style=flat-square)](https://www.sciencedirect.com/journal/intelligence-based-medicine)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.ibmed.2026.100354-green?style=flat-square)](https://doi.org/10.1016/j.ibmed.2026.100354)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)
[![Volume](https://img.shields.io/badge/Volume-13%20(2026)-orange?style=flat-square)](https://www.sciencedirect.com/science/article/pii/S2666521226000128)
[![Status](https://img.shields.io/badge/Status-Published-brightgreen?style=flat-square)]()
[![Framework](https://img.shields.io/badge/Framework-Gradient--Based%20DNM-purple?style=flat-square)]()

---

## Authors

**Dimas Chaerul Ekty Saputra** (a,c) -- **Affifah Mutiara Pertiwi** (a,c) -- **Dimas Adiputra** (b,c) -- **Dyah Putri Rahmawati** (a,c) -- **Alfian Ma'arif** (d,*) -- **Iswanto Suwarno** (e) -- **Nia Maharani Raharja** (f) -- **Hari Maghfiroh** (g) -- **Michael Angello Qadosy Riyadi** (h)

| Label | Affiliation |
|-------|-------------|
| a | Informatics Study Program, Telkom University, Surabaya Campus, Surabaya 60231, East Java, Indonesia |
| b | Electrical Engineering Study Program, Telkom University, Surabaya Campus, Surabaya 60231, East Java, Indonesia |
| c | Center of Excellence for Motion Technology for Safety Health and Wellness, Research Institute of Sustainable Society, Telkom University, Surabaya Campus, Indonesia |
| d | Department of Electrical Engineering, Universitas Ahmad Dahlan, Yogyakarta 55191, Indonesia |
| e | Department of Electrical Engineering, Universitas Muhammadiyah Yogyakarta, Yogyakarta 55183, Indonesia |
| f | Department of Information Engineering, UIN Sunan Kalijaga Yogyakarta, Yogyakarta 55281, Indonesia |
| g | Department of Electrical Engineering, Universitas Sebelas Maret, Surakarta 57126, Indonesia |
| h | Information Technology Study Program, Telkom University, Surabaya Campus, Surabaya 60231, East Java, Indonesia |

*Corresponding author: Alfian Ma'arif -- alfianmaarif@ee.uac.ac.id

---

## Introduction

Accurate and interpretable medical diagnosis remains a critical challenge in clinical decision support systems, driven by the heterogeneous nature of biomedical data and the limitations of conventional machine learning models. Medical datasets frequently exhibit nonlinear feature interactions, class imbalance, limited sample sizes, and heterogeneous attribute distributions that make robust generalization difficult.

Conventional neural networks such as multilayer perceptrons (MLPs) and convolutional neural networks (CNNs), while computationally capable, rely on globally applied linear summations followed by nonlinear activations. This approach oversimplifies the localized synaptic interactions that are characteristic of biological neurons and reduces model interpretability, which is a critical requirement in clinical settings.

Dendritic Neuron Models (DNMs), inspired by the nonlinear integration mechanisms observed in real neurons, offer a biologically grounded alternative. DNMs emulate multi-branch dendritic processing and somatic integration, enabling localized transformations at individual dendritic branches before aggregation at the soma. This hierarchical computation enhances representational granularity, adaptability, and interpretability.

Despite the growing body of DNM literature, most prior studies have focused on structural modifications or metaheuristic optimization strategies, with limited systematic attention given to the functional role of activation mechanisms within dendritic and somatic processing. This repository presents the official implementation and analysis from the corresponding published study, which addresses this gap through a comprehensive and activation-aware investigation of three dendritic architectures across five heterogeneous medical datasets.

---

## Research Objectives

The primary objectives of this study are as follows:

1. To systematically investigate how activation function pairings at the dendritic and somatic levels influence learning stability and classification performance in DNM variants.
2. To comparatively evaluate three dendritic architectures (Standard DNM, MDNN, and MODN) under a unified gradient-based optimization framework.
3. To assess model robustness and generalization capability across five heterogeneous medical datasets representing distinct pathological domains.
4. To provide conceptual analyses bridging empirical results with interpretability considerations related to activation behavior and dendritic depth.
5. To demonstrate that activation-aware dendritic modeling can achieve competitive diagnostic performance without computationally intensive metaheuristic optimization.

---

## Methodology

### Dendritic Architectures

Three dendritic neuron-based architectures are evaluated in this study:

**Standard DNM** -- A single dendritic neuron with M dendritic branches followed by one somatic aggregation unit. The forward propagation is defined as:

```
y_hat = f( sum_{j=1}^{M} g( sum_{i=1}^{d} w_{ij} x_i + b_j ) )
```

where g(.) is the dendritic activation function and f(.) is the somatic activation function.

**Multi-Dendritic Neural Network (MDNN)** -- Extends the Standard DNM by employing K parallel dendritic modules whose outputs are aggregated through an output activation layer:

```
y = Phi_o( sum_{k=1}^{K} s^(k) + b_o )
```

where each module computes an independent somatic output s^(k).

**Multi-In and Multi-Out Dendritic Neuron Layer (MODN)** -- Further extends MDNN to handle multi-class tasks by assigning independent dendritic-somatic modules to each output class c, enabling class-specific feature interaction learning.

### Activation Function Pairings

Six dendritic-somatic activation combinations are evaluated:

| Pair | Dendritic (g) | Somatic (f) |
|------|--------------|-------------|
| sigmoid-ReLU | Sigmoid | ReLU |
| ReLU-sigmoid | ReLU | Sigmoid |
| sigmoid-tanh | Sigmoid | Tanh |
| tanh-sigmoid | Tanh | Sigmoid |
| ReLU-tanh | ReLU | Tanh |
| tanh-ReLU | Tanh | ReLU |

### Gradient-Based Learning

Weight updates are governed by the gradient of the mean squared error:

```
Delta w_{ij} = eta (y - y_hat) f'( sum_k g(v_k) ) g'(v_j) x_i
```

The second derivative (Hessian) is also analyzed to assess curvature, convergence stability, and robustness characteristics of each configuration.

### Datasets

| Dataset | Features | Samples | Classes | Domain |
|---------|----------|---------|---------|--------|
| Anemia | 14 | 1281 | 9 | Hematology |
| Heart Disease | 13 | 303 | 2 | Cardiology |
| PIMA Indian Diabetes (PIDD) | 8 | 768 | 2 | Endocrinology |
| Breast Cancer Wisconsin (Diagnostic) | 30 | 569 | 2 | Oncology |
| Hepatitis | 19 | 155 | 2 | Hepatology |

### Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Epochs | 50 |
| Batch Size | 16 |
| Dropout Rate | 0.2 (after each dendritic layer) |
| Weight Initialization | Glorot Uniform (Xavier) |
| Cross-Validation | 10-fold Stratified (random_state = 42) |
| Feature Scaling | StandardScaler (fit on train only) |
| Loss Function | Sparse Categorical Crossentropy |
| Output Activation | Softmax |

---

## Results

### Best-Performing Configurations per Dataset

| Dataset | Best Model | Activation Pair | Accuracy | ROC-AUC |
|---------|-----------|-----------------|----------|---------|
| Anemia | MDNN | sigmoid-tanh | 0.9024 +/- 0.0204 | 0.9877 +/- 0.0055 |
| Heart Disease | Standard DNM | ReLU-sigmoid | 0.8314 +/- 0.0592 | 0.9070 +/- 0.0547 |
| PIDD | MDNN | tanh-sigmoid | 0.7721 +/- 0.0432 | 0.8427 +/- 0.0455 |
| Breast Cancer | Standard DNM / MODN | sigmoid-ReLU / ReLU-sigmoid | 0.9789 +/- 0.0172 | 0.9947 +/- 0.0084 |
| Hepatitis | MDNN | ReLU-sigmoid | 0.8775 +/- 0.0778 | 0.8706 +/- 0.0791 |

### Comparison with Conventional Baselines

| Dataset | Best DNM Accuracy | Random Forest | SVM | MLP |
|---------|------------------|---------------|-----|-----|
| Anemia | 0.9024 | 0.9821 | 0.7877 | 0.9032 |
| Heart Disease | 0.8314 | 0.8381 | 0.8313 | 0.7819 |
| PIDD | 0.7721 | 0.7577 | 0.7604 | 0.7110 |
| Breast Cancer | 0.9789 | 0.9561 | 0.9754 | 0.9684 |
| Hepatitis | 0.8775 | 0.8642 | 0.8508 | 0.8375 |

### Key Observations

- The sigmoid-tanh pairing consistently yields the strongest performance on hematological datasets characterized by moderate feature correlations, due to stable gradient behavior and enhanced nonlinear mapping.
- The ReLU-sigmoid pairing is most effective for datasets with sparse or skewed feature distributions (heart disease, hepatitis), where sparse dendritic activation and smooth probabilistic output are beneficial.
- The tanh-sigmoid pairing demonstrates superior suitability for metabolic datasets (PIDD), where input features are more evenly distributed around zero.
- MDNN consistently achieves the highest performance stability and adaptability across complex, imbalanced, and noisy datasets.
- Standard DNM and MODN are effective and computationally efficient for well-structured, highly separable datasets such as Breast Cancer Wisconsin.
- Statistical validation via Wilcoxon signed-rank tests (alpha = 0.05) confirms that best-performing configurations significantly outperform suboptimal alternatives in most datasets.

---

## Research Contributions

1. **Systematic Activation Analysis** -- A rigorous investigation of six dendritic-somatic activation function pairings is conducted, revealing how activation choice interacts with dendritic depth to influence gradient propagation, convergence, and classification performance.

2. **Unified Comparative Evaluation** -- Standard DNM, MDNN, and MODN are evaluated under a single gradient-based training framework, enabling fair and reproducible comparison across architectures without reliance on metaheuristic optimization.

3. **Multi-Domain Medical Validation** -- Experiments spanning five distinct medical domains (hematology, cardiology, endocrinology, oncology, hepatology) demonstrate the generalizability and cross-domain robustness of the proposed framework.

4. **Mathematical Formalization** -- Explicit analytical derivations for weight update rules, gradient flow, and Hessian-based curvature analysis provide a principled theoretical foundation for dendritic learning dynamics.

5. **Interpretability Insights** -- The localized processing of dendritic branches enables inspection of feature group contributions, offering a more transparent computational framework compared to monolithic MLP architectures.

6. **Efficiency Without Metaheuristics** -- The gradient-based framework achieves competitive performance while maintaining scalability and reproducibility, addressing the computational bottleneck of prior metaheuristic-dependent DNM studies.

---

## Limitations

- **Multi-class imbalance handling** -- No explicit resampling techniques or class-weighted loss functions were applied. Performance on highly imbalanced multi-class tasks (e.g., Anemia with nine classes including one class at 0.86%) may benefit from dedicated balancing strategies.
- **Dataset scale** -- All evaluated datasets are small to medium in size (155 to 1281 samples). Generalization to large-scale or multi-center clinical datasets has not been validated.
- **Post-hoc interpretability** -- Although the dendritic architecture offers inherent structural interpretability, no explicit post-hoc explainability techniques (e.g., SHAP, LIME) were applied to quantify feature importance.
- **Excitation-inhibition baselines** -- Recent DNM variants such as the Alternating Excitation-Inhibition Dendritic Neuron Model (ADNM) were not included as direct baselines. Their integration under the same experimental protocol remains as future work.
- **Temporal and sequential data** -- The current framework addresses static tabular medical data. Extension to sequential or longitudinal clinical records has not been explored.

---

## Future Work

- Integration of excitation-inhibition dendritic mechanisms (ADNM) into the comparative framework for a more complete evaluation of biologically inspired architectures.
- Extension of the dendritic framework to large-scale and multi-center clinical datasets with diverse demographic and acquisition characteristics.
- Incorporation of explicit post-hoc interpretability methods to quantify the contribution of individual dendritic branches and feature groups to diagnostic decisions.
- Exploration of hardware-level deployment on microcontroller platforms and System-on-Chip (SoC) environments for real-time, low-power edge medical diagnostics.
- Investigation of memory-aware gradient optimization and on-chip adaptive learning to support embedded intelligence in resource-constrained healthcare settings.
- Application of advanced data balancing strategies (e.g., SMOTE variants, class-weighted loss) to further improve performance on imbalanced multi-class medical datasets.

---

## Conclusion

This study presents a comprehensive evaluation of three dendritic neuron-based architectures (Standard DNM, MDNN, MODN) across five heterogeneous medical datasets under a systematic and activation-aware framework. The experimental results demonstrate that activation function pairing and dendritic depth are critical determinants of classification performance, convergence stability, and generalization capability in biomedical diagnosis tasks.

The MDNN with sigmoid-tanh achieved 0.9024 accuracy on the Anemia dataset, the Standard DNM with ReLU-sigmoid achieved 0.8314 on Heart Disease, the MDNN with tanh-sigmoid achieved 0.7721 on PIDD, both Standard DNM and MODN achieved 0.9789 on Breast Cancer, and the MDNN with ReLU-sigmoid achieved 0.8775 on Hepatitis. These results confirm that dendritic architectures trained with gradient-based optimization can achieve competitive and in several cases superior diagnostic performance compared to conventional baselines, without reliance on computationally intensive metaheuristic methods.

The findings establish a principled, activation-aware foundation for dendritic neuron modeling in clinical decision support, bridging biologically inspired computation with practical medical intelligence.

---

## Citation

### Cite the Article

```bibtex
@article{SAPUTRA2026100354,
  title   = {Optimization of dendritic neuron model framework through activation
             pairing for multidomain medical diagnosis},
  journal = {Intelligence-Based Medicine},
  volume  = {13},
  pages   = {100354},
  year    = {2026},
  issn    = {2666-5212},
  doi     = {10.1016/j.ibmed.2026.100354},
  url     = {https://www.sciencedirect.com/science/article/pii/S2666521226000128},
  author  = {Dimas Chaerul Ekty Saputra and Affifah Mutiara Pertiwi and
             Dimas Adiputra and Dyah Putri Rahmawati and Alfian Ma'arif and
             Iswanto Suwarno and Nia Maharani Raharja and Hari Maghfiroh and
             Michael Angello Qadosy Riyadi}
}
```

### Cite this Repository

```bibtex
@software{riyadi2026dnm,
  author    = {Michael Angello Qadosy Riyadi and
               Dimas Chaerul Ekty Saputra and
               Affifah Mutiara Pertiwi and
               Dimas Adiputra and
               Dyah Putri Rahmawati and
               Alfian Ma'arif and
               Iswanto Suwarno and
               Nia Maharani Raharja and
               Hari Maghfiroh},
  title     = {DNM Activation Pairing for Medical Diagnosis:
               Code and Experiments for Intelligence-Based Medicine},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/nnichaelangello/dnm-activation-pairing-medical-diagnosis-intelligence-based-medicine}
}
```

---

## License

This work is published under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You are free to share and adapt the material for any purpose, provided appropriate credit is given.

---

## Acknowledgements

This research was partially supported by the Informatics Study Program, Telkom University, Surabaya Campus, Indonesia. The authors acknowledge the Center of Excellence for Motion Technology for Safety Health and Wellness, Research Institute of Sustainable Society, Telkom University, Surabaya Campus, Indonesia, for institutional support.
