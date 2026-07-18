---
title: Drug Discovery with ML
tags:
  - ml-system-design
  - health-science
  - drug-discovery
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Drug Discovery with ML

> **Problem:** Design an ML system to accelerate drug discovery — from identifying therapeutic targets to generating and optimizing candidate molecules for clinical development.

???+ eli5 "🧸 Explain Like I'm 5"
    Drug discovery with ML is like having a virtual chemistry lab that can test a billion molecules on a computer in days instead of years in a physical lab. The system predicts which molecules are likely to bind to a disease target, filters out toxic ones, and ranks the survivors for real-world testing. Because wet lab experiments are expensive, the ML system must be so accurate that scientists can focus their limited lab budget on only the best candidates.

---

## Problem Framing

Drug discovery is one of the most expensive and failure-prone processes in science. Traditional drug development takes 10–15 years and costs $1–2B per approved drug, with >90% failure rate in clinical trials. ML can dramatically accelerate the early stages — target identification, hit discovery, and lead optimization.

### The Drug Discovery Pipeline

```mermaid
graph LR
    A[Target<br/>Identification] --> B[Hit Discovery<br/>Virtual Screening]
    B --> C[Lead Optimization<br/>Property Prediction]
    C --> D[Preclinical<br/>ADMET + Toxicity]
    D --> E[Clinical Trials]
    E --> F[Approval]

    style A fill:#e3f2fd
    style B fill:#e8f5e8
    style C fill:#fff3e0
    style D fill:#fce4ec

    A -.- G["ML: Target-disease<br/>association"]
    B -.- H["ML: Virtual screening,<br/>molecular generation"]
    C -.- I["ML: Property prediction,<br/>multi-objective optimization"]
    D -.- J["ML: ADMET prediction,<br/>toxicity modeling"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Where ML Adds Value

| Stage | Traditional Approach | ML Approach | Speedup |
|-------|---------------------|-------------|---------|
| Target identification | Literature review, GWAS | Knowledge graph embedding, causal inference | 2–5x |
| Hit discovery | High-throughput screening (millions of assays) | Virtual screening of billions of compounds | 100–1000x |
| Lead optimization | Medicinal chemist intuition + synthesis | Generative models + property prediction | 5–10x |
| ADMET profiling | In-vitro assays, animal studies | Predictive models to triage before wet lab | 3–5x |

---

## Molecular Representations

How you represent molecules fundamentally determines what the model can learn.

### Representation Comparison

| Representation | Structure | Captures | Limitations |
|---------------|-----------|----------|-------------|
| SMILES string | `CC(=O)OC1=CC=CC=C1C(=O)O` | 2D topology as text | Multiple valid SMILES for one molecule; not permutation invariant |
| Molecular fingerprint | Fixed-length bit vector (e.g., ECFP4) | Substructure presence | Loses global topology; fixed resolution |
| Molecular graph | Nodes (atoms) + edges (bonds) | Full 2D topology | Doesn't capture 3D conformation directly |
| 3D conformer | Atom coordinates in 3D space | Spatial arrangement | Conformer generation is expensive; multiple valid conformers |
| SELFIES | `C1CC1C(=O)O` | Syntactically valid always | Less human-readable than SMILES |

### Graph Neural Networks for Molecules

```mermaid
graph TD
    subgraph Input
        A[Molecule] --> B[Atom Features<br/>atomic number, charge, hybridization]
        A --> C[Bond Features<br/>type, conjugated, ring]
    end

    subgraph GNN
        B --> D[Message Passing Layers]
        C --> D
        D --> E[Graph-level Readout]
        E --> F[Molecular Embedding]
    end

    subgraph Output Heads
        F --> G[Property Prediction]
        F --> H[Activity Prediction]
        F --> I[Toxicity Prediction]
    end

    style D fill:#e8eaf6
    style F fill:#f3e5f5

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Message passing:** Each atom aggregates information from its neighbors iteratively. After K layers, each atom embedding captures the K-hop neighborhood.

```text
h_v^(k) = UPDATE(h_v^(k-1), AGGREGATE({h_u^(k-1) : u ∈ N(v)}))
```

Common GNN variants for molecules:

| Variant | Key Idea | When to Use |
|---------|----------|-------------|
| GCN | Mean aggregation of neighbors | Simple baseline |
| GAT | Attention-weighted aggregation | When neighbor importance varies |
| MPNN | General message-passing framework | Standard choice for molecular property prediction |
| SchNet / DimeNet | Continuous filters on 3D distances | When 3D geometry matters (binding, conformations) |
| Equiformer | SE(3)-equivariant transformers | 3D-aware, state-of-the-art for geometric tasks |

---

## Property Prediction

### Key Molecular Properties

| Property | Type | Why It Matters | Difficulty |
|----------|------|---------------|------------|
| Solubility (LogP, LogS) | Continuous | Drug must dissolve to be absorbed | Moderate |
| Binding affinity (Ki, IC50) | Continuous | Must bind target protein tightly | Hard |
| Toxicity (LD50, hERG) | Binary / Continuous | Must not harm the patient | Very hard |
| BBB permeability | Binary | Must cross blood-brain barrier for CNS drugs | Moderate |
| Metabolic stability (CYP450) | Continuous | Must not be metabolized too quickly | Hard |
| Synthetic accessibility | Score 1-10 | Must be feasible to manufacture | Moderate |

### Multi-Task Property Prediction

```mermaid
graph TD
    A[Molecular Input<br/>SMILES or Graph] --> B[Shared Encoder<br/>GNN or Transformer]
    B --> C[Shared Representation]

    C --> D[Solubility Head]
    C --> E[Toxicity Head]
    C --> F[Binding Affinity Head]
    C --> G[BBB Permeability Head]
    C --> H[Metabolic Stability Head]

    D --> I[Multi-task Loss<br/>Weighted sum]

    style C fill:#e8eaf6
    style I fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why multi-task?** Molecular properties share underlying chemistry. Learning that halogens affect both solubility and toxicity transfers knowledge. Multi-task models also handle data scarcity — a molecule with solubility data but no toxicity label still contributes to shared representations.

---

## Molecular Generation

Instead of screening existing molecules, generate novel ones optimized for desired properties.

### Generative Approaches

```mermaid
graph TD
    A[Molecular Generation] --> B{Approach}

    B --> C[VAE-based]
    B --> D[GAN-based]
    B --> E[RL-based]
    B --> F[Diffusion]
    B --> G[LLM-based]

    C --> C1[Encode molecule → latent space<br/>Decode → new molecule]
    D --> D1[Generator creates molecules<br/>Discriminator scores realism]
    E --> E1[Agent modifies molecules<br/>Reward = property score]
    F --> F1[Iterative denoising<br/>from random 3D coordinates]
    G --> G1[Train on SMILES corpus<br/>Generate with sampling]

    style A fill:#e8eaf6

linkStyle default stroke:#888,stroke-width:1.5px;
```

### VAE for Molecular Generation

```python
# Simplified molecular VAE architecture

class MolecularVAE(nn.Module):
    def __init__(self, vocab_size, latent_dim=256):
        super().__init__()
        # Encoder: SMILES → latent distribution
        self.encoder = nn.LSTM(vocab_size, 512, num_layers=3)
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

        # Decoder: latent → SMILES
        self.decoder = nn.LSTM(vocab_size + latent_dim, 512, num_layers=3)
        self.output = nn.Linear(512, vocab_size)

    def encode(self, x):
        _, (h, _) = self.encoder(x)
        return self.fc_mu(h[-1]), self.fc_logvar(h[-1])

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, max_len=128):
        # Autoregressive decoding with latent vector injected at each step
        generated = []
        input_token = start_token
        hidden = None
        for _ in range(max_len):
            z_expanded = z.unsqueeze(1).expand(-1, 1, -1)
            input_with_z = torch.cat([input_token, z_expanded], dim=-1)
            output, hidden = self.decoder(input_with_z, hidden)
            token_logits = self.output(output.squeeze(1))
            input_token = sample_or_argmax(token_logits)
            generated.append(input_token)
            if input_token == end_token:
                break
        return generated

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
```

### Guided Generation with Property Optimization

```python
# Optimize latent vector to maximize desired properties

def optimize_molecule(vae, property_model, target_props, n_steps=100):
    """Navigate latent space to find molecules with desired properties."""
    # Start from a known good molecule
    z = vae.encode(seed_molecule)
    z.requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=0.01)

    for step in range(n_steps):
        molecule = vae.decode(z)
        props = property_model(molecule)

        # Multi-objective loss
        loss = 0
        for prop_name, target_value in target_props.items():
            loss += (props[prop_name] - target_value) ** 2

        # Penalize invalid molecules
        loss += validity_penalty(molecule)

        # Regularize to stay near data manifold
        loss += 0.01 * torch.norm(z)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return vae.decode(z)
```

---

## AlphaFold and Structure-Based Design

### AlphaFold Impact on Drug Discovery

```mermaid
graph LR
    A[Protein Sequence] --> B[AlphaFold 2/3]
    B --> C[3D Protein Structure]
    C --> D[Binding Site Identification]
    D --> E[Virtual Docking]
    E --> F[Binding Affinity Ranking]

    C --> G[Protein-Protein<br/>Interaction Sites]
    G --> H[PPI Inhibitor Design]

    style B fill:#e3f2fd
    style C fill:#e8f5e8

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Before AlphaFold | After AlphaFold |
|-----------------|-----------------|
| Experimental structure required (X-ray, cryo-EM) — months to years | Predicted structure in minutes |
| Only ~20% of human proteome had structures | Nearly complete structural coverage |
| Structure-based design limited to well-characterized targets | Any protein with a sequence can get a predicted structure |
| Homology modeling for related proteins only | De novo prediction for novel folds |

### Protein-Ligand Docking

Given a protein structure (from AlphaFold or experiment) and a candidate molecule, predict how they bind:

| Method | Approach | Speed | Accuracy |
|--------|----------|-------|----------|
| AutoDock / Vina | Physics-based scoring + search | Minutes per compound | Good for known binding sites |
| DiffDock | Diffusion over binding poses | Seconds per compound | State-of-the-art for blind docking |
| EquiBind | SE(3)-equivariant GNN | Milliseconds | Fast but less accurate for novel proteins |
| DeepDock | Learned scoring function | Seconds | Depends heavily on training data |

---

## Virtual Screening

Screen billions of candidate molecules against a target to find hits.

### Screening Pipeline

```mermaid
graph TD
    A[Compound Library<br/>10^9 molecules] --> B[Fast Filter<br/>Drug-likeness rules<br/>Lipinski, PAINS]
    B --> C[~10^7 candidates]
    C --> D[ML Property Prediction<br/>Activity, ADMET]
    D --> E[~10^5 candidates]
    E --> F[Molecular Docking<br/>Binding affinity]
    F --> G[~10^3 candidates]
    G --> H[Expert Review +<br/>Synthesis Prioritization]
    H --> I[~100 molecules]
    I --> J[Wet Lab Validation]

    style A fill:#ffcdd2
    style C fill:#fff9c4
    style E fill:#c8e6c9
    style G fill:#e3f2fd
    style I fill:#f3e5f5

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Pre-Filtering with ML

| Filter | What It Removes | Speed |
|--------|----------------|-------|
| Lipinski's Rule of 5 | Molecules unlikely to be orally bioavailable | Instant |
| PAINS filter | Pan-assay interference compounds (false positives) | Instant |
| ML activity classifier | Inactive compounds | Fast (batch GPU inference) |
| ML ADMET triage | Toxic or non-absorbable compounds | Fast |
| Diversity sampling | Redundant similar molecules | Moderate |

---

## Multi-Objective Optimization

A drug must satisfy many properties simultaneously — this is fundamentally a multi-objective optimization problem.

### The Pareto Frontier

```mermaid
graph TD
    A[Candidate Molecule Pool] --> B[Evaluate All Objectives]
    B --> C[Compute Pareto Front]
    C --> D{Select Candidates}

    D --> E[High Efficacy<br/>Moderate Safety]
    D --> F[High Safety<br/>Moderate Efficacy]
    D --> G[Balanced<br/>All properties]

    style C fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Optimization Objectives

| Objective | Metric | Constraint Type |
|-----------|--------|----------------|
| Target potency | IC50 < 100 nM | Hard threshold |
| Selectivity | Ratio vs off-targets > 100x | Hard threshold |
| Solubility | LogS > -4 | Soft threshold |
| Permeability | Papp > 10^-6 cm/s | Soft threshold |
| Metabolic stability | t½ > 30 min (human microsomes) | Soft threshold |
| hERG safety | IC50 > 10 μM | Hard threshold (cardiac safety) |
| Synthetic accessibility | SA score < 4 | Cost constraint |

### Bayesian Optimization for Lead Optimization

```python
# Bayesian optimization loop for molecular optimization

from botorch.fit import fit_gpytorch_model
from botorch.acquisition import qExpectedImprovement
from botorch.models import MultiTaskGP

def optimize_leads(seed_molecules, property_predictors, n_iterations=50):
    """Iteratively optimize molecules using Bayesian optimization."""
    candidates = seed_molecules
    all_results = []

    for i in range(n_iterations):
        # Evaluate candidates (in practice, batch wet-lab or compute)
        properties = evaluate_properties(candidates, property_predictors)

        # Fit surrogate models for each property
        models = {}
        for prop_name in property_predictors:
            models[prop_name] = MultiTaskGP(
                train_X=molecular_features(candidates),
                train_Y=properties[prop_name]
            )
            fit_gpytorch_model(models[prop_name])

        # Acquire new candidates via multi-objective expected improvement
        acquisition = qExpectedImprovement(
            model=models,
            best_f=compute_pareto_front(all_results)
        )

        # Generate and score candidate molecules
        new_candidates = generate_candidates(
            latent_space, acquisition, n_candidates=100
        )
        candidates = select_top_k(new_candidates, k=20)
        all_results.extend(zip(candidates, properties))

    return pareto_front(all_results)
```

---

## Data Challenges

### Small Datasets Problem

| Data Source | Typical Size | Quality | Challenge |
|------------|-------------|---------|-----------|
| ChEMBL | ~2M bioactivity records | Moderate | Noisy, heterogeneous assays |
| PubChem | ~300M activity outcomes | Low-Moderate | Inconsistent formats |
| PDBBind | ~20K protein-ligand complexes | High | Very small for deep learning |
| ZINC | ~1B virtual compounds | N/A (computed) | No experimental labels |
| Internal pharma data | 10K–100K compounds | High | Proprietary, not shareable |

### Strategies for Small Data

| Strategy | How It Helps |
|----------|-------------|
| Transfer learning | Pre-train on large unlabeled corpus (ZINC), fine-tune on small labeled set |
| Self-supervised learning | Mask atom prediction, contrastive learning on molecular graphs |
| Data augmentation | SMILES enumeration (multiple canonical SMILES), 3D conformer generation |
| Few-shot learning | Meta-learning across assays; predict new target with few examples |
| Active learning | Iteratively select most informative molecules to test |

### Distribution Shift

Models trained on known drug-like molecules may fail for novel chemical space:

```mermaid
graph LR
    A[Training Distribution<br/>Known Drug-like Space] --> B{Model}
    C[Novel Chemical Space<br/>Macro cycles, PROTACs] --> B
    B --> D[Unreliable Predictions]

    D --> E["Mitigation:<br/>Uncertainty quantification,<br/>applicability domain,<br/>ensemble disagreement"]

    style D fill:#ffcdd2
    style E fill:#c8e6c9

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Deployment Considerations

### System Architecture

```mermaid
graph TB
    subgraph Data Layer
        A[Chemical Databases<br/>ChEMBL, PubChem, PDB] --> B[Data Pipeline<br/>Standardization, dedup]
        C[Internal Lab Data<br/>Assay results] --> B
        B --> D[Feature Store<br/>Precomputed embeddings]
    end

    subgraph Model Layer
        D --> E[Property Prediction<br/>Multi-task GNN]
        D --> F[Virtual Screening<br/>Embedding similarity + docking]
        D --> G[Molecular Generation<br/>VAE + RL optimization]
        G --> H[Validity Filter<br/>Chemistry rules]
    end

    subgraph Decision Layer
        E --> I[Candidate Ranker<br/>Multi-objective]
        F --> I
        H --> I
        I --> J[Medicinal Chemist<br/>Review Interface]
        J --> K[Synthesis Queue]
    end

    style D fill:#e3f2fd
    style I fill:#fff3e0
    style J fill:#f3e5f5

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Evaluation Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Validity rate | % of generated molecules that are chemically valid | >95% |
| Uniqueness | % of generated molecules that are novel | >90% |
| Drug-likeness | QED (quantitative estimate of drug-likeness) | >0.5 |
| Diversity | Tanimoto distance between generated molecules | High |
| Hit rate | % of virtual hits confirmed active in wet lab | >10% (vs <0.1% random) |
| Pareto optimality | # of objectives simultaneously satisfied | Maximize |

---

## Interview Tips

1. **Know molecular representations cold.** Be ready to explain SMILES, molecular graphs, and 3D conformers — when to use each, and the trade-offs. Graph-based approaches dominate modern molecular ML.

2. **Multi-objective optimization is the core challenge.** A molecule that binds tightly but is toxic is useless. Frame drug discovery as a Pareto optimization problem across efficacy, safety, and manufacturability.

3. **AlphaFold changed the game.** Know its impact: structure prediction enabling structure-based design for any protein with a sequence, not just those with experimental structures.

4. **Discuss the data problem honestly.** Drug discovery has small, noisy datasets. Show you know strategies: transfer learning, self-supervised pre-training, data augmentation (SMILES enumeration), and active learning.

5. **Virtual screening is a funnel.** Explain the multi-stage filtering: rule-based → ML-based → docking → expert review → wet lab. Each stage trades speed for accuracy.

6. **Molecular generation is exciting but overhyped.** Acknowledge that generated molecules often fail in wet lab. The gap between computational promise and experimental reality is a common follow-up question.

7. **Know what makes this different from standard ML.** Chemical validity constraints, the expense of labels (each data point requires wet-lab synthesis), and the multi-objective nature make this fundamentally different from image classification or NLP.

---

## System Design Summary

| Component | Technology | Key Consideration |
|-----------|-----------|-------------------|
| Molecular representation | Graph neural networks, 3D-equivariant models | Capture topology + geometry |
| Property prediction | Multi-task GNN (MPNN, Equiformer) | Share knowledge across properties |
| Molecular generation | VAE + RL, diffusion models | Balance novelty vs validity |
| Structure prediction | AlphaFold 2/3 | Enable structure-based design |
| Virtual screening | Embedding similarity + docking funnel | Billions → hundreds efficiently |
| Multi-objective optimization | Bayesian optimization, Pareto methods | Simultaneous property optimization |
| Data management | Chemical databases, standardized pipelines | SMILES canonicalization, dedup |
| Serving | Batch screening + interactive optimization | Chemists need responsive tools |

---

*Next: [Medical Imaging Systems](medical-imaging-systems.md) — ML for automated radiology and pathology analysis.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are graph neural networks preferred over SMILES strings for molecular property prediction?", "options": ["SMILES strings are always ambiguous", "GNNs capture full 2D topology including atom-bond relationships, while SMILES loses structural information", "GNNs are faster to train", "SMILES cannot represent ring structures"], "correct": 1, "explanation": "GNNs represent molecules as graphs with atoms as nodes and bonds as edges, capturing full 2D topology. Message passing allows each atom to aggregate information from neighbors. SMILES strings are text representations that lose explicit structural relationships and aren&#39;t permutation invariant."}, {"question": "What is the key advantage of multi-task property prediction in drug discovery?", "options": ["It reduces training time by 50%", "Molecular properties share underlying chemistry — shared representations transfer knowledge and handle data scarcity", "It eliminates the need for labeled data", "It produces separate models for each property"], "correct": 1, "explanation": "Multi-task learning shares representations across related molecular properties (solubility, toxicity, binding affinity). A molecule with solubility data but no toxicity label still contributes to shared representations, transferring chemical knowledge across tasks."}, {"question": "How does the virtual screening pipeline reduce billions of candidates to hundreds?", "options": ["Random sampling from the compound library", "Multi-stage funnel: rule-based filters (Lipinski, PAINS) → ML activity prediction → molecular docking → expert review → wet lab validation", "Using only the most expensive model on all candidates", "Manual review by medicinal chemists from the start"], "correct": 1, "explanation": "The screening funnel applies increasingly expensive and accurate filters: fast rule-based filters remove drug-like violations, ML models predict activity and ADMET properties, docking scores binding affinity, experts prioritize synthesis, and wet lab validates the top candidates."}, {"question": "What is the primary challenge of molecular generation with VAEs?", "options": ["VAEs cannot generate novel molecules", "Generated molecules often fail in wet lab — the gap between computational promise and experimental reality is significant", "VAEs require too much training data", "VAEs can only modify existing molecules, not generate new ones"], "correct": 1, "explanation": "While VAEs can navigate latent space to optimize molecular properties, generated molecules frequently fail experimental validation. Chemical validity constraints, synthesizability, and the multi-objective nature of drug properties make the computational-to-experimental gap a major challenge."}, {"question": "Why is Bayesian optimization well-suited for lead optimization in drug discovery?", "options": ["It requires no labeled data", "It efficiently explores the molecular space with few expensive wet-lab experiments by building surrogate models of property landscapes", "It generates molecules directly", "It replaces the need for domain expertise"], "correct": 1, "explanation": "Bayesian optimization builds surrogate models (Gaussian processes) of molecular property landscapes and uses acquisition functions to select the most informative molecules to test next. This maximizes information gained per expensive wet-lab experiment, making it ideal for optimizing multiple properties simultaneously."}]'></div>

<div class="flashcard-deck" data-deck-id="drug-discovery-ml" data-cards='[{"front": "What is the role of ML in drug discovery?", "back": "ML accelerates drug discovery by predicting molecular properties, screening millions of compounds virtually, designing novel molecules, and predicting clinical trial outcomes."}, {"front": "How does virtual screening work in drug discovery?", "back": "ML models (graph neural networks on molecular graphs, transformers on SMILES strings) predict binding affinity between candidate molecules and protein targets. Top candidates are tested experimentally."}, {"front": "What is the data scarcity challenge in drug discovery ML?", "back": "High-quality molecular activity data is expensive to generate. Techniques include transfer learning (pretrain on large public datasets, fine-tune on proprietary data), active learning, and data augmentation."}, {"front": "How does generative chemistry design novel molecules?", "back": "VAEs, GANs, or diffusion models learn the distribution of known active molecules and generate novel candidates with desired properties (binding affinity, synthesizability, ADME properties)."}, {"front": "What is the challenge of predicting clinical trial outcomes?", "back": "Only ~10% of drug candidates succeed in clinical trials. ML models predict trial outcomes from preclinical data, molecular properties, and historical trial data. The signal is weak and data is sparse."}, {"front": "How are drug discovery ML models validated?", "back": "Retrospective validation on held-out experimental data, prospective validation where model predictions are tested in the lab, and external validation on independent datasets. Models are also benchmarked on established public datasets."}, {"front": "What regulatory considerations apply to AI-discovered drugs?", "back": "FDA requires validation of AI-discovered candidates through standard clinical trial phases. The AI component must be documented for reproducibility. Explainability of molecular design decisions is increasingly important."}]'></div>
