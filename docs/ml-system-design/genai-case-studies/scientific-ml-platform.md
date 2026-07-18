---
title: "Design a Scientific ML Platform for Drug Discovery"
tags:
  - genai
  - system-design
  - drug-discovery
  - computational-biology
  - active-learning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Scientific ML Platform for Drug Discovery

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [ML Platform Design](../../ml-system-design/infrastructure/ml-platform-design.md)
    - [AI for Science: Molecular Modeling](../../deep-learning/ai-for-science/scientific-ml-foundations.md)
    - [AI for Science: Structure Prediction](../../deep-learning/ai-for-science/protein-structure-prediction.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Drug discovery used to mean chemists manually testing thousands of molecules in a lab. This ML platform lets computers screen millions of virtual molecules first, predicting which ones are likely to bind to a target protein, and ranks them so scientists only run wet lab experiments on the most promising ones. The 10× hit rate improvement means you find real drug candidates faster — the platform coordinates model training, virtual screening, and lab experiment planning in a tight active-learning loop.

## Problem Statement

> **Interviewer prompt:** Design an ML platform for AI-driven drug discovery at a biotech startup. The platform must ingest molecular data from multiple sources, train property prediction models (solubility, toxicity, binding affinity), run generative screening loops to propose novel molecules, integrate with wet lab validation workflows, and use active learning to prioritize which experiments to run next. Target: 5,000 virtual screenings per week, 100 wet lab experiments per week, and a 10× improvement in hit rate compared to traditional high-throughput screening.

## TL;DR

This is a closed-loop scientific ML platform combining generative AI with experimental validation. The core innovation is the **active learning loop**: generative model proposes candidates → property predictors filter → wet lab validates → results retrain the models. The hardest problems are data sparsity (only ~100 experiments/week), noisy biological assays, and the need for interpretable predictions that chemists trust.

## Clarifying Questions to Ask

- **Target discovery stage**: Are we in hit discovery (finding initial active molecules) or lead optimization (improving existing candidates)? The data and model requirements differ significantly.
- **Assay types**: What experimental assays are available? Binding affinity (quantitative), cell viability (binary), ADME properties (multi-class)? Each requires a different prediction head.
- **Data sources**: Internal screening data, public databases (ChEMBL, PubChem, ZINC), or literature mining? Data integration is a major challenge.
- **Chemist trust**: Do chemists need interpretable predictions (which atoms contribute to activity), or are black-box predictions acceptable? Trust issues often limit ML adoption in drug discovery.
- **Infrastructure constraints**: On-premise (regulated data) or cloud? Drug discovery data often has IP sensitivity.

## High-Level Architecture

```mermaid
graph TD
    A[Data Sources<br/>ChEMBL / PubChem / Internal] --> B[Unified Data Lake<br/>Parquet + Zarr]
    B --> C[Molecular Featurizer<br/>Graph / Fingerprint / 3D]
    C --> D[Property Predictors<br/>GraphNN / Transformer / RF]
    D --> E[Generative Model<br/>VAE / Flow Matching / Diffusion]
    E --> F[Virtual Screening<br/>Pipeline]
    F --> G[Active Learning<br/>Selector]
    G --> H[Experiment Queue<br/>Prioritized]
    H --> I[Wet Lab<br/>Synthesize + Assay]
    I --> J[Results Ingester]
    J --> B

    K[Chemist Dashboard<br/>Interpretability + Visualizations] --> D
    J --> K

    L[Model Registry<br/>Versioned Predictors] --> D
    L --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is an **active learning system for molecular discovery** with three core ML components and a closed-loop feedback pipeline:

1. **Property prediction**: Predict molecular properties (solubility, toxicity, binding affinity, ADME) from molecular structure. Each property is a regression or classification head.
2. **Generative screening**: Generate novel molecular structures with desired properties. Filter through property predictors to create a candidate pool.
3. **Active learning**: Select which candidates to synthesize and test in the wet lab, maximizing information gain per experiment.

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Property prediction R² (regression) | >0.6 for each property |
| Virtual screening enrichment factor | >10× at 1% FPR |
| Hit rate (active molecules found) | >10% (from ~1% baseline) |
| Wet lab experiments per week | 100 |
| Virtual screening throughput | 5,000/week |
| Active learning efficiency | 2× improvement over random selection |
| Cycle time (design → synthesis → test) | <2 weeks |

## Step 2: Data

### Molecular Data Pipeline

| Data Source | Size | Format | Frequency |
|-------------|------|--------|-----------|
| ChEMBL | 2M+ compounds | SMILES + assays | Quarterly update |
| PubChem | 100M+ compounds | SDF + bioactivity | Monthly update |
| ZINC | 200M+ compounds | SMILES + properties | Annual snapshot |
| Internal screening | 10K–100K compounds | Proprietary + assay results | Continuous |
| Literature mining | 1M+ extracted | Text + SMILES | Weekly |

### Data Integration Challenges

- **Compound deduplication**: Same molecule, different salt forms, different stereochemistry. Use InChIKey for canonical deduplication.
- **Assay normalization**: Different labs measure the same property differently (IC50, Ki, %inhibition). Normalize to a common scale with confidence weights.
- **Missing data**: Most molecules have data for only 1–2 properties out of 20+. Use multi-task learning to share signal across properties.

### Molecular Featurization

| Featurization | Pros | Cons | Best for |
|---------------|------|------|----------|
| Morgan fingerprints (ECFP) | Fast, well-understood | Loss of 3D information | Baseline models |
| Molecular graph (GNN) | Captures topology | Message passing can over-smooth | Property prediction |
| 3D conformer (EQx/NeuralPL) | Captures 3D geometry | Expensive to compute | Binding affinity |
| Transformer (MolFormer) | Pretrained, rich embeddings | Computationally heavy | Generative models |

**Our pipeline:** Multi-resolution featurization. Morgan fingerprints for fast filtering, graph vectors for property prediction, 3D conformer for binding affinity.

## Step 3: Model

### Property Prediction Models

Train separate prediction heads sharing a common molecular embedding:

- **Solubility (logS)**: Regression. GNN + attention-based readout. Dataset: AqSolDB (10K compounds). MAE target: <0.5 log units.
- **Toxicity (hERG, AMES)**: Binary classification. Graph transformer. Dataset: Tox21 (12K compounds). AUC target: >0.85.
- **Binding affinity (pIC50)**: Regression with uncertainty. 3D-aware GNN (Equiformer) + confidence prediction. Dataset: BindingDB (1M+ measurements). RMSE target: <1.0 log units.
- **ADME properties**: Multi-task classification (Caco-2 permeability, metabolic stability, plasma protein binding). Dataset: 50K+ internal measurements.

### Generative Screening Loop

```text
Step 1: Train generative model on known active molecules (100–1,000)
Step 2: Generate 100K novel molecules (VAE decoder sampling)
Step 3: Filter by property predictors → keep top 10K
Step 4: Diversity filter (Tanimoto similarity <0.5 to any existing candidate) → 5K diverse candidates
Step 5: Active learning selector → top 100 for synthesis
Step 6: Wet lab synthesis + assay
Step 7: Retrain all models with new data
Step 8: Repeat
```

### Generative Model

- **Model**: Latent diffusion model on molecular graph embeddings. The diffusion process operates in the latent space of a pretrained molecular VAE.
- **Conditioning**: Condition on desired properties (e.g., logS > -4, pIC50 > 7). Classifier-free guidance.
- **Diversity control**: Use rejection sampling to enforce diversity in the generated pool.

### Active Learning

The key question: which 100 molecules to synthesize out of 5,000 candidates?

**Acquisition functions to consider:**

| Strategy | Formula | When to Use |
|----------|---------|-------------|
| Uncertainty sampling | argmax σ²(x) | Exploration phase (early) |
| Expected improvement | argmax E[max(0, f(x) - f*)] | Exploitation phase (late) |
| Max-min diversity | argmax min sim(x, X_test) | Diversity exploration |
| Batch BALD | argmax I(y; θ | x, D_train) | Information-theoretic |

**Our choice:** Batch BALD (Bayesian Active Learning by Disagreement) — selects candidates where ensemble members disagree most, balancing exploration and exploitation. Retrain with an ensemble of 5 property prediction models and measure prediction variance.

## Step 4: Wet Lab Integration

### Experimental Queue

```text
Monday morning: Active learning outputs top-100 candidates
  → Chemist reviews (triage): ~4 hours
  → Compound availability check: ~1 hour
  → Synthesis planning (for novel compounds): ~2 hours

Tuesday–Friday:
  → Synthesis (8–12 compounds/day): 10 chemists parallel
  → Purification + QC: 1 day
  → Assay testing: 2 days
  → Results recorded: end of week

Following week: Results ingested, models retrained, next cycle
```

### Feedback Loop Latency

- **Design → synthesis → test**: 1–2 weeks per cycle.
- **Model retraining**: Triggered after each batch of 100 results. Fine-tune property predictors (30 min), retrain generator on new actives (2 hours).
- **Goal**: Each cycle should improve hit rate. Track hit rate over cycles — if it plateaus, the generative model may be stuck in a local optimum.

### Wet Lab Validation Integration

- **ELN (Electronic Lab Notebook) integration**: Parse experimental results automatically. Standardize units, flags, and confidence scores.
- **Result confidence**: Flag results with high variability (poor assay reproducibility). Downweight in model training.
- **Failed compounds**: Record why a compound failed synthesis (not just bioassay results). This is valuable negative data.

## Step 5: Edge Cases

### Data Sparsity

At 100 experiments/week, you accumulate ~5,000 data points per year. That's tiny for deep learning.

**Mitigations:**
- **Multi-task learning**: Share signal across related properties. A model predicting 20 properties jointly uses all data for all properties.
- **Pretrained molecular embeddings**: Start with MolFormer or ChemBERTa embeddings. Only train a small prediction head on proprietary data.
- **Uncertainty quantification**: Every prediction must include confidence. Low-confidence predictions shouldn't be used for go/no-go decisions.

### Noisy Assay Data

Biological assays have high variability. IC50 measurements can vary by 2–3× between replicates.

**Mitigations:**
- **Replicate consistency**: Only use measurements with consistent replicates (CV < 20%).
- **Noise-aware loss**: Use heteroscedastic loss where the model predicts both mean and variance. Noisy data points get high variance, reducing their influence.
- **Assay quality scoring**: Flag low-quality assays (Z-factor < 0.5) and exclude from training.

### Chemical Space Coverage

The generative model will explore chemical space near known actives. But the most interesting discoveries are often in unexplored regions.

**Mitigations:**
- **Diversity acquisition**: Include a diversity term in the acquisition function. Force exploration of novel scaffolds even if predicted activity is lower.
- **Scaffold hopping**: Track Murcko scaffold coverage. If the scaffold library is saturated, add a scaffold diversity bonus.
- **External validation**: Periodically screen random diverse molecules from ZINC to validate that the model isn't overconfident in unexplored regions.

### Interpretability and Chemist Trust

Chemists won't synthesize a molecule just because a model says it's active. They need to understand why.

**Solutions:**
- **Attention visualization**: Show which atoms the GNN attends to for a given property prediction.
- **Feature attribution**: Integrated gradients on the molecular graph. Highlight atoms/functional groups contributing to predicted activity.
- **Similarity analytics**: Show top-5 known molecules similar to the proposed molecule, with their known activities.
- **Counterfactual explanations**: "What if we replace this carbonyl with an amide?" Show how the prediction changes.

## Common Mistakes

1. **Ignoring assay noise**: Biological data is noisy. Training without uncertainty quantification leads to overconfident models that fail in validation.
2. **Over-reliance on public data**: ChEMBL and PubChem cover well-studied targets. For novel targets, you may have <100 data points. Start with simple models.
3. **No diversity in generative screening**: Generating molecules too similar to known actives yields no novel scaffolds. Always include diversity filters.
4. **Treating wet lab as a black box**: Design of Experiments (DoE) principles apply. The ML team must understand synthesis feasibility, assay timelines, and compound stability.
5. **Batch size too large**: Active learning works best with small, informative batches. Submitting 1,000 compounds overwhelms the wet lab and delays the feedback loop. 100 compounds/week is a good cadence.
6. **No model registry**: As the platform evolves, you need versioned models for audit and reproducibility. Drug discovery is regulated; you must be able to trace which model version proposed each molecule.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | Biotech startup, hit discovery, 100 experiments/week, 10× hit rate improvement |
| 3–7 min | Data Pipeline | ChEMBL/PubChem/ZINC integration, deduplication, assay normalization, featurization |
| 7–11 min | Property Prediction | Multi-task GNN, solubility/toxicity/binding affinity heads, uncertainty quantification |
| 11–15 min | Generative Screening | Latent diffusion, property conditioning, diversity filtering, virtual screening loop |
| 15–19 min | Active Learning | Batch BALD, exploration vs exploitation, candidate selection for wet lab |
| 19–23 min | Wet Lab Integration | 1–2 week feedback cycle, ELN parsing, retraining cadence, result confidence |
| 23–27 min | Edge Cases | Data sparsity, noisy assays, chemical space coverage, interpretability |
| 27–30 min | Evaluation & Iteration | Hit rate per cycle, enrichment factor, active learning efficiency, chemist adoption |

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Understanding that biological data is sparse and noisy — this changes everything about model architecture
    - Active learning design: not just uncertainty sampling, but batch BALD with diversity constraints
    - Practical knowledge of molecular featurization trade-offs (fingerprint vs graph vs 3D)
    - Awareness that chemists need interpretable predictions, not black boxes
    - Realistic feedback loop latency — 1–2 weeks per cycle, not real-time
    - The distinction between hit discovery and lead optimization stages

**Common question phrasings:**

- "Design an ML platform for drug discovery at a startup."
- "How do you handle data sparsity in drug discovery ML?"
- "How would you design the active learning loop for molecule selection?"
- "How do you integrate wet lab feedback into your ML pipeline?"
- "What features should a molecular model use?"

## Connections

- **Prerequisite:** [ML Platform Design](../../ml-system-design/infrastructure/ml-platform-design.md) — platform infrastructure patterns
- **Related:** [AI for Science: Molecular Modeling](../../deep-learning/ai-for-science/scientific-ml-foundations.md) — molecular GNNs and featurization
- **Related:** [AI for Science: Structure Prediction](../../deep-learning/ai-for-science/protein-structure-prediction.md) — protein structure for binding affinity
- **Next:** [Diffusion Models](../../genai/multimodal/diffusion-models.md) — generative molecular design

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is uncertainty quantification critical for property prediction models in drug discovery?", "options": ["It makes the model run faster", "Biological assay data is noisy and sparse — uncertainty prevents overconfident predictions that could waste expensive wet lab resources", "It is required by FDA regulations", "It reduces model size"], "correct": 1, "explanation": "Drug discovery data has high noise (CV > 20% for many assays) and is extremely sparse (~5K points/year at 100 experiments/week). Without uncertainty quantification, a model can be confidently wrong, leading chemists to synthesize compounds that don&#39;&#39;t work. Predicting both mean and variance enables safe decision-making."}, {"question": "What is the purpose of the diversity filter in the generative screening loop?", "options": ["To reduce the number of candidates below the wet lab throughput limit", "To prevent the generative model from proposing molecules too similar to known compounds, ensuring novel scaffold discovery", "To filter out molecules that are too expensive to synthesize", "To ensure all molecules pass ADME filters"], "correct": 1, "explanation": "Without a diversity filter, the generative model tends to produce variants of known active molecules (local exploration). A Tanimoto similarity filter removes candidates similar to existing compounds, forcing exploration of new chemical space. This is essential for finding novel scaffolds, not just analogs."}, {"question": "Why does the active learning loop use Batch BALD instead of simple uncertainty sampling?", "options": ["Batch BALD is faster to compute", "Simple uncertainty sampling would select redundant candidates with similar structures, all near the decision boundary. Batch BALD accounts for correlation between candidates, selecting a diverse set of informative experiments", "Batch BALD requires less data", "Uncertainty sampling doesn&#39;&#39;t work for molecular data"], "correct": 1, "explanation": "Standard uncertainty sampling independently picks the highest-uncertainty candidates, which tend to be similar molecules near the same decision boundary. Batch BALD uses mutual information to select a batch where candidates disagree across ensemble members, naturally encouraging diversity and maximizing total information gain per experiment."}, {"question": "How does the platform handle the cold-start problem when only 100 data points exist for a new target?", "options": ["It rejects the target as infeasible", "It uses multi-task learning with pretrained molecular embeddings, sharing signal from related targets and requiring only a small fine-tuning head on the 100 proprietary data points", "It generates 10,000 synthetic data points from public data", "It only uses rule-based filters for new targets"], "correct": 1, "explanation": "Multi-task learning across all properties shares statistical signal. Pretrained molecular embeddings (MolFormer, ChemBERTa) provide rich feature representations learned from millions of compounds. Only a small prediction head needs training on the sparse target data. This is significantly more sample-efficient than training from scratch."}, {"question": "What is the role of the chemist dashboard in the platform?", "options": ["To track how many experiments the wet lab has completed", "To provide interpretable predictions (attention maps, feature attribution, similar known molecules, counterfactual explanations) that help chemists trust and act on ML recommendations", "To display real-time GPU utilization", "To manage cloud infrastructure costs"], "correct": 1, "explanation": "Chemists are the end users of the platform. They need to understand why a molecule is predicted to be active before investing synthesis resources. The dashboard shows which atoms contribute to predictions, similar known molecules with known activities, and counterfactual modifications. Without this trust layer, ML recommendations are ignored."}]' />

<div class="flashcard-deck" data-deck-id="scientific-ml-platform" data-cards='[{"front": "Why is uncertainty quantification critical for property prediction models in drug discovery?", "back": "Biological assay data is noisy (CV > 20%) and extremely sparse (~5K points/year at 100 experiments/week). Without uncertainty quantification, a model can be confidently wrong, wasting expensive wet lab resources."}, {"front": "What is the purpose of the diversity filter in the generative screening loop?", "back": "To prevent the generative model from proposing molecules too similar to known compounds, ensuring novel scaffold discovery. A Tanimoto similarity filter removes candidates similar to existing compounds."}, {"front": "Why does the active learning loop use Batch BALD instead of simple uncertainty sampling?", "back": "Simple uncertainty sampling selects redundant candidates with similar structures near the decision boundary. Batch BALD accounts for correlation between candidates, selecting a diverse set of informative experiments."}, {"front": "What are the three levels of molecular featurization used in the pipeline?", "back": "Morgan fingerprints for fast filtering, molecular graph vectors for property prediction, and 3D conformer representations for binding affinity prediction."}, {"front": "How does the system handle data sparsity with only 100 experiments per week?", "back": "Multi-task learning shares signal across 20+ related properties. Pretrained molecular embeddings (MolFormer) reduce the amount of proprietary data needed. Every prediction includes uncertainty."}, {"front": "What interpretability techniques help chemists trust model predictions?", "back": "Attention visualization showing which atoms the GNN attends to, integrated gradients for feature attribution, similarity analytics showing top-5 known similar molecules, and counterfactual explanations."}]'></div>


## Sources

- [AI for Science: Molecular Modeling](../../deep-learning/ai-for-science/scientific-ml-foundations.md)
- [AI for Science: Structure Prediction](../../deep-learning/ai-for-science/protein-structure-prediction.md)
- [ML Platform Design](../../ml-system-design/infrastructure/ml-platform-design.md)
- [Batch BALD: Efficient Acquisition Functions for Bayesian Active Learning (Kirsch et al., 2019)](https://arxiv.org/abs/1906.08158)
- [MolFormer: A Large-Scale Molecular Language Model (Ross et al., 2022)](https://arxiv.org/abs/2203.00204)
- [Equiformer: Equivariant Graph Attention Transformer (Liao et al., 2023)](https://arxiv.org/abs/2302.07800)
