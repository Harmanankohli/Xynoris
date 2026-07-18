---
title: "Molecular Generation & Drug Discovery"
tags:
  - deep-learning
  - ai-for-science
  - drug-discovery
  - molecular-generation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Molecular Generation & Drug Discovery

## TL;DR

Drug discovery is a $100M-$2B, 10-15 year process to bring a single drug to market. AI accelerates it by generating novel molecules with desired properties, predicting properties from structure, and screening billions of candidates virtually. Molecular representation is the first challenge — how do you represent a molecule for a neural network? Three dominant formats: SMILES strings (linear text), molecular graphs (atoms + bonds), and 3D coordinates (atom positions + charges). Generative models (VAEs, GANs, flow-based, diffusion) learn the distribution of valid molecules and sample novel ones. Property prediction (QSAR, GNN-based) filters generated molecules by desired characteristics. The full pipeline: generate → predict → filter → optimize → validate.

## Intuition

Drug discovery is fundamentally a search problem. There are an estimated $10^{60}$ drug-like molecules — more than atoms in the solar system. Pharmaceutical chemistry explores a tiny fraction of this space. AI generative models are like a chemist who has seen millions of molecules and internalizes the "rules" of molecular validity: which atom combinations are stable, which bond patterns are feasible, which 3D shapes are favorable. Given a target property (bind to this protein, be soluble in water, cross the blood-brain barrier), the model searches the chemical space to propose molecules that satisfy all constraints.

The hard part isn't generating molecules — it's generating molecules that are **valid** (stable, synthesizable), **novel** (not just memorized from training), and **active** (have the desired biological effect).

## How It Works

### Molecular Representation

The choice of representation determines what the model can learn:

#### SMILES (Simplified Molecular Input Line Entry System)

A string-based representation: `CCO` is ethanol, `CC(=O)O` is acetic acid.

**Advantages**: Simple, compact, compatible with sequence models (RNNs, Transformers).
**Disadvantages**: Fragile — a small change in the string can produce a completely different molecule. Many valid SMILES strings map to invalid molecules. Not unique — the same molecule can have many SMILES representations.

#### Molecular Graphs

Atoms = nodes, bonds = edges. The natural representation for GNNs.

**Advantages**: Chemistry is local — properties depend on local atomic environments (functional groups). GNNs naturally capture this. Invariant to graph isomorphism (canonicalization possible).
**Disadvantages**: Harder to generate (sequential generation with validity constraints). Doesn't include 3D geometry unless extended.

#### 3D Coordinates

Positions and types of all atoms in 3D space.

**Advantages**: Full geometric information — binding depends on 3D shape. Enables physics-based scoring.
**Disadvantages**: Requires conformer generation (expensive). Rotational/translational equivariance required. Not unique — molecules have multiple conformations.

#### Molecular Fingerprints

Fixed-size binary or count vectors encoding substructure presence.

**Advantages**: Fast to compute, compatible with standard ML models (random forest, XGBoost). Industry standard for decades.
**Disadvantages**: Lossy — can't reconstruct molecule from fingerprint. Limited expressivity.

### Generative Models

#### VAE for Molecules

Encode a molecule into a continuous latent vector, decode to generate new molecules. Chemical validity constraints are critical — the decoder must produce valid SMILES or molecular graphs.

**Key challenge**: The latent space must be smooth — nearby points decode to similar valid molecules. This is harder for discrete molecular structures than for continuous data (images).

**Loss function**:

$$\mathcal{L} = \underbrace{-\mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{Reconstruction}} + \underbrace{\beta \cdot D_{KL}(q_\phi(z|x) \parallel p(z))}_{\text{KL regularization}} + \underbrace{\lambda \cdot \mathcal{L}_{\text{validity}}}_{\text{Validity constraint}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This extends the standard VAE loss with a chemistry-specific third term. **−E[log p_θ(x|z)]** is reconstruction: how accurately can the decoder regenerate molecule **x** from latent code **z** sampled by the encoder **q_ϕ(z|x)**? **β · D_KL(q_ϕ(z|x) ∥ p(z))** is the KL regularization with weight **β** — pushing the encoder's distribution toward the standard Gaussian prior **p(z)** so the latent space is smooth and sample-able. **λ · ℒ_validity** is the new term: a penalty that fires whenever the decoder outputs a chemically impossible molecule (invalid SMILES, broken valence rules). **λ** controls how strictly chemistry must be obeyed.

The validity loss penalizes generation of chemically invalid molecules.

#### GANs for Molecules

Generator produces molecular graphs or SMILES; discriminator distinguishes real from generated. **MolGAN** generates molecular graphs directly with a GAN framework using a graph convolutional discriminator and a reward network for property optimization.

**Challenge**: Discrete outputs (molecular graphs, SMILES) are non-differentiable, making GAN training unstable for molecular generation.

#### Flow-Based Models

Invertible transformations between a simple prior (Gaussian) and molecular distribution. Exact likelihood evaluation — no approximation.

**GraphAF**: Autoregressive flow that generates molecular graphs atom-by-atom and bond-by-bond. Sequential generation with validity checks at each step.

#### Diffusion Models

The current state-of-the-art for molecular generation. Learn to denoise random noise into valid molecular structures.

**Key approaches**:
- **EDM (Equivariant Diffusion Model)**: Diffusion on 3D molecular coordinates with SE(3) equivariance. Generates both atom types and positions.
- **GeoDiff**: Diffusion on molecular conformation generation — given a graph, generate 3D coordinates.
- **DiG (Diffusion Generative model)**: Score-based diffusion for molecular graph generation.

**DDPM objective for molecules**:

$$\mathcal{L} = \mathbb{E}_{t, \epsilon, \mathcal{M}} \left[ \| \epsilon - \epsilon_\theta(\mathcal{M}_t, t) \|^2 \right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **ℳ** is a real molecule from the training set. **t** is a diffusion step drawn randomly from 1 to T. **ε** is the noise added to create **ℳ_t** (the noisy molecule at step **t**). **ε_θ(ℳ_t, t)** is the denoising network's prediction of what noise was added. The loss **‖ε − ε_θ(ℳ_t, t)‖²** squares the difference between the real noise and the predicted noise. Minimizing it trains the network to reverse diffusion — to "imagine" the clean molecule underneath any level of noise. At generation time, start from pure noise and repeatedly apply the denoiser.

where $\mathcal{M}_t$ is the molecule at diffusion step $t$, progressively noised from the true molecule $\mathcal{M}_0$.

### Property Prediction (QSAR/QSPR)

Quantitative Structure-Activity/Property Relationships predict molecular properties from structure. This is a regression/classification problem that filters generated molecules.

#### GNN-Based Property Prediction

Message-passing GNNs are the current state-of-the-art for molecular property prediction:

$$h_v^{(k)} = \text{UPDATE}^{(k)}\left( h_v^{(k-1)}, \sum_{u \in \mathcal{N}(v)} \text{MESSAGE}^{(k)}(h_v^{(k-1)}, h_u^{(k-1)}, e_{uv}) \right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **h_v^(k)** is atom **v**'s feature vector after **k** message-passing layers. **MESSAGE^(k)** takes atom **v**'s current features **h_v^(k-1)**, neighbor **u**'s features **h_u^(k-1)**, and the bond features **e_{uv}** (bond type, length) to produce a message from **u** to **v**. Summing over all neighbors **N(v)** aggregates their chemical context. **UPDATE^(k)** then combines the aggregate with the atom's own features, producing a richer representation that now "knows" about the local chemical neighborhood.

$$y = \text{READOUT}(\{h_v^{(L)} : v \in V\})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    After **L** layers, each atom **v** in the molecule (**V** = all atoms) has a final embedding **h_v^(L)** encoding its chemical context. **READOUT** collapses these atom vectors into a single molecular property prediction **y** — e.g., sum them (size-sensitive) or average them (size-invariant). This vector goes into a final MLP to predict the property of interest (LogP, toxicity, binding affinity). The whole pipeline: atoms → message passing → molecule vector → property.

**Common properties**: LogP (solubility), toxicity, binding affinity, ADME (absorption, distribution, metabolism, excretion), synthetic accessibility.

#### Multi-Task Learning

Train one model to predict many properties simultaneously. This improves generalization (shared representations) and handles missing labels (some molecules have only a subset of properties measured).

$$\mathcal{L} = \sum_{t=1}^T w_t \cdot \mathcal{L}_t(y_t, \hat{y}_t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **T** is the number of molecular properties being predicted simultaneously (e.g., T=5: LogP, toxicity, solubility, potency, selectivity). For each task **t**, **ℒ_t(y_t, ŷ_t)** measures the prediction error between the true property **y_t** and the predicted property **ŷ_t**. **w_t** is a task weight — upweight rarer or more important properties. The total loss sums all task losses; gradients from all tasks flow back into the shared molecular encoder, forcing it to learn representations that are useful for predicting all properties at once rather than just one.

where $T$ is the number of tasks and $w_t$ weights each task's importance.

### Virtual Screening and AI-Driven Drug Discovery Pipeline

The modern AI-driven pipeline:

```text
1. Target Identification
   ↓
2. Hit Discovery (AI generation + virtual screening)
   ├── Generate 10^6-10^9 candidate molecules (generative model)
   ├── Filter by Lipinski's rule of 5 (molecular weight, LogP, H-bond donors/acceptors)
   ├── Predict properties (GNN-based property models)
   ├── Dock against target protein (structure-based or ligand-based)
   └── Select top 10^3-10^4 candidates
   ↓
3. Lead Optimization (AI-guided)
   ├── Generate analogs of hits
   ├── Predict ADME/Tox properties
   ├── Optimize for multi-property balance
   └── Select ~100 candidates for synthesis
   ↓
4. In vitro Validation
   └── Test in biochemical and cellular assays
   ↓
5. Preclinical Development
```

**Key AI contributions**:
- **Generative models** expand the search space beyond known chemical libraries.
- **Property prediction** filters without synthesis — she heuristic filtering.
- **Active learning** selects which molecules to synthesize next, reducing experimental iterations.
- **Multi-property optimization** balances potency, selectivity, solubility, and toxicity.

## Code Implementation

### Molecular Graph VAE with SMILE

This implements a simple VAE that encodes molecules into a latent space and generates valid SMILES strings using a recurrent decoder with chemical validity constraints.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdmolops
import numpy as np

# Character vocabulary for SMILES
SMILES_CHARS = [
    'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I',
    'c', 'n', 'o', 's', 'p',                    # aromatic
    '(', ')', '[', ']', '=', '#', '-', '+',     # branching, bonds, charge
    '1', '2', '3', '4', '5', '6', '7', '8', '9',  # ring numbers
    'H', '@', '/', '\\',  # stereochemistry, direction
    ' '  # padding token
]
CHAR_TO_IDX = {c: i for i, c in enumerate(SMILES_CHARS)}
VOCAB_SIZE = len(SMILES_CHARS)
MAX_LEN = 100


class MolecularGraphEncoder(nn.Module):
    """Simple GNN encoder for molecular graphs."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)
        self.conv1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x, adj, edge_attr):
        """
        x: (N, node_dim)
        adj: (N, N) adjacency matrix
        edge_attr: (N, N, edge_dim) edge features
        """
        N = x.size(0)
        h = self.node_embed(x)
        e = self.edge_embed(edge_attr)

        # Message passing (2 layers)
        for conv in [self.conv1, self.conv2]:
            neighbor_h = adj @ h  # aggregate neighbor features
            h = F.relu(conv(torch.cat([h, neighbor_h], dim=-1)))

        # Graph-level readout (sum pooling)
        h_graph = h.sum(dim=0)  # (hidden_dim,)

        mu = self.fc_mu(h_graph)
        logvar = self.fc_logvar(h_graph)
        return mu, logvar


class SMILESDecoder(nn.Module):
    """RNN decoder that generates SMILES from latent vectors."""

    def __init__(self, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.embedding = nn.Embedding(VOCAB_SIZE, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, VOCAB_SIZE)

    def forward(self, z, target_smiles=None, teacher_forcing_ratio=0.5, max_len=MAX_LEN):
        """Generate SMILES. If target_smiles provided, use teacher forcing."""
        batch_size = z.size(0)
        h0 = self.latent_to_hidden(z).unsqueeze(0)  # (1, B, H)

        if target_smiles is not None and self.training:
            # Teacher forcing
            embeddings = self.embedding(target_smiles)  # (B, L, H)
            output, _ = self.gru(embeddings, h0)
            logits = self.fc_out(output)  # (B, L, V)
            return logits

        # Autoregressive generation
        input_token = torch.full((batch_size, 1), CHAR_TO_IDX[' '], dtype=torch.long, device=z.device)
        hidden = h0
        outputs = []

        for _ in range(max_len):
            embedded = self.embedding(input_token)
            output, hidden = self.gru(embedded, hidden)
            logits = self.fc_out(output.squeeze(1))
            probs = F.softmax(logits, dim=-1)
            input_token = torch.multinomial(probs, 1)
            outputs.append(input_token)

        return torch.cat(outputs, dim=1)  # (B, L)


class MolecularVAE(nn.Module):
    """VAE for molecular generation combining graph encoder and SMILES decoder."""

    def __init__(self, node_dim, edge_dim, hidden_dim, latent_dim):
        super().__init__()
        self.encoder = MolecularGraphEncoder(node_dim, edge_dim, hidden_dim, latent_dim)
        self.decoder = SMILESDecoder(latent_dim, hidden_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, adj, edge_attr, target_smiles=None):
        mu, logvar = self.encoder(x, adj, edge_attr)
        z = self.reparameterize(mu, logvar)

        if target_smiles is not None:
            logits = self.decoder(z, target_smiles=target_smiles)
            return logits, mu, logvar
        return self.decoder(z), mu, logvar

    def loss(self, logits, target_smiles, mu, logvar, beta=1.0):
        """VAE loss with reconstruction + KL divergence."""
        recon_loss = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            target_smiles.reshape(-1),
            ignore_index=CHAR_TO_IDX[' '],
        )
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta * kl_loss

    def generate_valid_smiles(self, z, max_attempts=100):
        """Generate SMILES and check chemical validity with RDKit."""
        with torch.no_grad():
            for _ in range(max_attempts):
                tokens = self.decoder(z, max_len=MAX_LEN)
                smiles_str = ''.join(SMILES_CHARS[t.item()] for t in tokens[0])

                # Remove padding
                smiles_str = smiles_str.split(' ')[0]

                # Check validity with RDKit
                mol = Chem.MolFromSmiles(smiles_str)
                if mol is not None:
                    return Chem.MolToSmiles(mol)  # Canonicalize

        return None


# --- Usage ---
# node_dim = 5   # atom features: atomic number, degree, formal charge, etc.
# edge_dim = 3   # bond features: bond type, stereo, conjugation
# hidden_dim = 128
# latent_dim = 32
#
# model = MolecularVAE(node_dim, edge_dim, hidden_dim, latent_dim)
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
#
# # Training loop (simplified)
# for epoch in range(100):
#     for batch in dataloader:
#         x, adj, edge_attr, smiles = batch
#         logits, mu, logvar = model(x, adj, edge_attr, smiles)
#         loss = model.loss(logits, smiles, mu, logvar)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#
# # Generate valid molecules
# z = torch.randn(1, latent_dim)
# valid_smiles = model.generate_valid_smiles(z)
# print(f"Generated molecule: {valid_smiles}")
```

### Property Prediction with GNN

```python
class MolecularPropertyPredictor(nn.Module):
    """GNN-based multi-task property predictor."""

    def __init__(self, node_dim, edge_dim, hidden_dim, num_tasks):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)

        self.mp_layers = nn.ModuleList([
            nn.Linear(hidden_dim * 2, hidden_dim)
            for _ in range(3)
        ])

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Multi-task output heads
        self.task_heads = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_tasks)
        ])

    def forward(self, x, adj, edge_attr):
        h = F.relu(self.node_embed(x))
        mask = (adj > 0).float()

        for mp in self.mp_layers:
            neighbor_h = (mask @ h) / (adj.sum(dim=1, keepdim=True) + 1e-8)
            h = F.relu(mp(torch.cat([h, neighbor_h], dim=-1)))

        h_graph = h.sum(dim=0)  # graph-level
        h_graph = self.readout(h_graph)
        return torch.cat([head(h_graph) for head in self.task_heads])
```

## Interview Angle

- **"What are the three main molecular representations used in deep learning and when would you use each?"** — SMILES (string, for sequence models), molecular graphs (for GNNs), 3D coordinates (for equivariant models). SMILES is simplest but fragile. Graphs are natural for property prediction. 3D is necessary for binding affinity but computationally expensive.

- **"Why is chemical validity a challenge for molecular generation and how do you enforce it?"** — Generated molecules must satisfy valency rules, ring constraints, and synthetic feasibility. You enforce validity through: (1) validity loss terms during training, (2) post-hoc filtering with RDKit, (3) constrained generation (autoregressive with validity checks at each step).

- **"Compare the four main generative model families for molecules."** — VAEs: smooth latent space but blurry generations. GANs: sharp but unstable training with discrete outputs. Flow-based: exact likelihood but computationally expensive. Diffusion: current SOTA, handles discrete and continuous data, but slow sampling.

- **"How does multi-task learning improve molecular property prediction?"** — Training one model on many properties simultaneously shares representations across tasks (e.g., learning about solubility helps with LogP prediction). It also handles missing labels naturally — some molecules have measured potency but not toxicity. The shared encoder learns general molecular features.

- **"What is the AI-driven drug discovery pipeline and where does AI add the most value?"** — Target → Generate → Predict → Filter → Optimize → Validate. AI adds the most value in two stages: (1) generative modeling expands the chemical search space beyond known libraries, and (2) virtual screening filters millions of candidates computationally, avoiding expensive synthesis of poor candidates.

## Common Follow-Up Questions

1. How do you handle multi-modal property optimization (e.g., maximize potency while minimizing toxicity)?
2. What is synthetic accessibility scoring and why is it important in molecular generation?
3. How do you evaluate whether a generative model is truly generating novel molecules vs. memorizing training data?
4. What is the role of docking in AI-driven drug discovery, and how accurate is it?
5. How do you handle the cold start problem — generating molecules for a new target with no known binders?

## Common Mistakes

- **Generating molecules that are chemically invalid.** Always filter with RDKit validity checks. Up to 50% of raw generated molecules can be invalid depending on the generation method.
- **Using only one property filter.** Molecules need to satisfy dozens of constraints simultaneously (potency, selectivity, solubility, permeability, toxicity, metabolic stability). Optimizing for a single property leads to molecules that fail in later stages.
- **Not checking for synthetic accessibility.** Many AI-generated molecules are impossible or impractical to synthesize. Include synthetic accessibility scoring (SA Score) or retrosynthesis feasibility filtering.
- **Training property prediction models on biased datasets.** Public databases (ChEMBL, PubChem) are heavily biased toward easy-to-measure properties and common chemotypes. A property model trained on public data may fail on novel chemotypes.
- **Over-relying on virtual screening without experimental validation.** The false positive rate of even the best docking and property prediction models is high. Always validate computationally prioritized molecules experimentally.

## Connections

- **→ [Scientific ML Foundations](scientific-ml-foundations.md)**: GNNs and equivariant architectures are the building blocks for molecular models.
- **→ [Protein Structure Prediction](protein-structure-prediction.md)**: Structure-based drug design depends on predicted protein structures.
- **→ [Materials Discovery](materials-discovery.md)**: Molecular generation for drug discovery shares methods with materials generation.
- **→ [Graph Neural Networks](../architectures/graph-neural-networks.md)**: The foundational architecture for molecular graph processing.
- **→ [Autoencoders & VAEs](../architectures/autoencoders-vaes.md)**: Generative modeling framework for molecular VAEs.

## Where to Go Next

- Continue to [Materials Discovery](materials-discovery.md) for generative approaches in materials science.
- Explore [Scientific ML Foundations](scientific-ml-foundations.md) for the architectural principles.
- Study [Protein Structure Prediction](protein-structure-prediction.md) for the protein targets used in drug design.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is molecular graph a more natural representation than SMILES for property prediction?", "options": ["Graphs are faster to compute than SMILES strings", "Chemical properties depend on local atomic environments (functional groups), and GNNs naturally capture this through message passing on the bond graph", "SMILES strings cannot represent all molecules", "Graphs require less memory than SMILES"], "correct": 1, "explanation": "Molecular properties depend on local chemical environments. GNNs directly capture this through message passing\u2014each atom aggregates information from its bonded neighbors. SMILES is a linear encoding that loses this spatial locality."}, {"question": "What is the main challenge of using GANs for molecular generation?", "options": ["GANs require more data than VAEs", "Molecular structures are discrete (graphs, SMILES), making gradient flow from the discriminator to the generator difficult", "GANs cannot generate molecules with more than 50 atoms", "GANs are too slow for practical applications"], "correct": 1, "explanation": "Unlike images (continuous pixels), molecular graphs and SMILES strings are discrete outputs. The standard GAN training procedure requires differentiability through the generator\u2019s output, which is problematic for discrete structures."}, {"question": "What is the purpose of the validity loss term in a molecular VAE loss function?", "options": ["To make the latent space continuous", "To penalize the model when it generates chemically invalid molecules", "To ensure the encoder produces normally distributed latent vectors", "To reduce the dimensionality of the latent space"], "correct": 1, "explanation": "The validity loss penalizes generation of molecules that violate chemical rules (incorrect valency, impossible ring structures, etc.). Without it, the VAE generates mostly invalid molecules even if reconstruction loss is optimized."}, {"question": "In the AI-driven drug discovery pipeline, where does AI add the most value?", "options": ["Target identification and preclinical trials", "Generative modeling to expand the chemical search space and virtual screening to filter millions of candidates computationally", "Clinical trial design and patient stratification", "Patent filing and regulatory submission"], "correct": 1, "explanation": "AI adds the most value in (1) generative modeling, which proposes novel molecules beyond known chemical libraries, and (2) virtual screening, which computationally filters millions of candidates before expensive synthesis and testing."}, {"question": "What is multi-task learning in the context of molecular property prediction?", "options": ["Training multiple models on different subsets of the data", "Training one model to predict many properties simultaneously, sharing representations across tasks", "Training a model sequentially on different properties", "Using different loss functions for different molecule types"], "correct": 1, "explanation": "Multi-task learning trains a single model on multiple property prediction tasks (solubility, toxicity, binding affinity) simultaneously. The shared encoder learns general molecular features that benefit all tasks, and the model naturally handles missing labels\u2014some molecules have only a subset of measured properties."}]'></div>

<div class="flashcard-deck" data-deck-id="molecular-generation-drug-discovery" data-cards='[
  {"front": "Why is molecular graph a more natural representation than SMILES for property prediction?", "back": "Chemical properties depend on local atomic environments (functional groups), and GNNs naturally capture this through message passing on the bond graph."},
  {"front": "What is the main challenge of using GANs for molecular generation?", "back": "Molecular structures are discrete (graphs, SMILES), making gradient flow from the discriminator to the generator difficult."},
  {"front": "What is the purpose of the validity loss term in a molecular VAE?", "back": "To penalize the model when it generates chemically invalid molecules such as those with incorrect valency or impossible ring structures."},
  {"front": "What are the three main molecular representations used in deep learning?", "back": "SMILES strings (for sequence models), molecular graphs (for GNNs), and 3D coordinates (for equivariant models)."},
  {"front": "Compare the four generative model families for molecules.", "back": "VAEs give smooth latent space but blurry generations. GANs are sharp but unstable with discrete outputs. Flow-based models give exact likelihood but are expensive. Diffusion is current SOTA."},
  {"front": "What common mistake do people make when generating molecules with AI?", "back": "Generating molecules that are chemically invalid. Always filter with RDKit validity checks because up to 50% of raw generations can be invalid."},
  {"front": "Where does AI add the most value in the drug discovery pipeline?", "back": "Generative modeling expands chemical search space beyond known libraries, and virtual screening filters millions of candidates computationally before expensive synthesis."}
]'></div>

## Sources

- Gomez-Bombarelli, R. et al. (2018). "Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules." *ACS Central Science*. — Molecular VAE pioneer.
- De Cao, N. & Kipf, T. (2018). "MolGAN: An implicit generative model for small molecular graphs." *ICML Workshop*. — GAN for molecular graphs.
- Hoogeboom, E. et al. (2022). "Equivariant Diffusion for Molecule Generation in 3D." *ICML*. — EDM (equivariant diffusion).
- Shi, C. et al. (2020). "GraphAF: a Flow-based Autoregressive Model for Molecular Graph Generation." *ICLR*. — Flow-based molecular generation.
- Gilmer, J. et al. (2017). "Neural Message Passing for Quantum Chemistry." *ICML*. — MPNN framework.
- Ramsundar, B. et al. (2019). "Deep Learning for the Life Sciences." O'Reilly. — Practical guide to AI in drug discovery.

