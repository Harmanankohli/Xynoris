---
title: "Materials Discovery"
tags:
  - deep-learning
  - ai-for-science
  - materials-discovery
  - gnome
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Materials Discovery

## TL;DR

Materials discovery is the problem of finding novel crystalline materials with desired properties — battery electrolytes with high ionic conductivity, catalysts with high activity, semiconductors with specific band gaps. Google DeepMind's GNoME (Graph Networks for Materials Exploration) discovered 2.2 million new crystal structures, including 52,000 novel lithium-ion conductors. Crystal structure prediction (CSP) is the materials analog of protein folding but harder: you have periodic boundary conditions, variable unit cells, and space group symmetries (230 space groups vs. 20 amino acids). GNN-based surrogate models predict materials properties (formation energy, band gap) as fast surrogates for DFT calculations. Generative models design new crystal structures conditioned on target properties.

## Intuition

Imagine trying to find a needle in a haystack where you don't know what a needle looks like. That's materials discovery. You want a material with specific properties (high lithium conductivity, low formation energy, specific band gap), and you need to search a combinatorial space of elements, crystal structures, and stoichiometries.

Before AI, this was done by intuition and luck — a chemist synthesizes a few dozen candidates per year. AI changes this by: (1) predicting properties millions of times faster than DFT calculations, (2) searching the combinatorial space systematically, (3) generating novel crystal structures that humans wouldn't think of.

The key difference from drug discovery: materials must be **periodic** (repeating unit cells), **stable** (thermodynamically, not just synthetically feasible), and **synthesizable** (the predicted structure must be achievable experimentally).

## How It Works

### Crystal Structure Prediction vs. Protein Folding

Crystal structure prediction (CSP) shares goals with protein folding (predict 3D structure from composition) but has fundamental differences:

| Aspect | Protein Folding | Crystal Structure Prediction |
|--------|----------------|---------------------------|
| Building blocks | 20 amino acids | 90+ naturally occurring elements |
| Periodicity | No (single molecule) | Yes (repeating unit cell) |
| Symmetries | No enforced symmetry | 230 space groups |
| Unit cell | N/A | Variable size, shape, angles |
| Interactions | Intra-molecular | Intra + inter-molecular (long-range) |
| Stability metric | Free energy (folding) | Formation energy per atom |
| Evaluation | RMSD to experiment | Match to X-ray diffraction |

The additional degrees of freedom make CSP significantly harder. For a given composition, you need to predict:
- The **unit cell** (lattice parameters a, b, c, angles α, β, γ)
- The **atom positions** within the unit cell (fractional coordinates)
- The **space group** (symmetry operations)
- The **thermodynamic stability** (formation energy relative to competing phases)

### GNoME (Graph Networks for Materials Exploration)

DeepMind's GNoME is the materials discovery equivalent of AlphaFold — a large-scale AI system that discovered 2.2 million new crystal structures.

**Architecture**:
- **GNN-based surrogate model**: Predicts formation energy per atom from crystal graph (atoms as nodes, neighbor bonds as edges, periodic boundary conditions encoded in edge construction).
- **Active learning loop**: The GNN predicts energies for millions of candidate structures → DFT validates the most promising or uncertain ones → retrain GNN with new DFT data → repeat.

**Key results**:
- 2.2 million new crystal structures predicted to be stable
- 52,000 novel lithium-ion conductors (for battery applications)
- 380,000+ stable materials predicted under current materials project constraints
- 736 predicted materials already independently synthesized and validated (as of publication)

**Why GNoME works**: The GNN learns to approximate DFT calculations with high accuracy (MAE ≈ 11 meV/atom for formation energy). Combined with active learning, the system iteratively expands the space of known stable materials.

### Materials Property Prediction

The core ML task: predict material properties from structure/composition. GNN-based surrogate models replace DFT for fast screening.

#### Formation Energy Prediction

Formation energy determines whether a material is thermodynamically stable:

$$E_f = E_{\text{crystal}} - \sum_i n_i E_i^{\text{reference}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **E_f** is the formation energy — how much energy is released (negative) or required (positive) when you assemble the crystal from its constituent elements. **E_crystal** is the total DFT energy of the fully assembled crystal. The sum **Σ nᵢ Eᵢ^reference** subtracts the reference energies: **nᵢ** is the number of atoms of element **i** in the unit cell, and **Eᵢ^reference** is the DFT energy of that element in its standard state (e.g., solid iron). A negative **E_f** means the crystal is thermodynamically stable — it wants to exist as a compound rather than as separate elements.

where $E_f$ is the formation energy per atom, $E_{\text{crystal}}$ is the total energy from DFT, and $E_i^{\text{reference}}$ is the reference energy of each element in its standard state.

Negative formation energy → stable. More negative → more stable.

#### Band Gap Prediction

The band gap determines electronic properties — insulator (large gap), semiconductor (moderate gap), conductor (no gap).

GNN models predict band gap from crystal structure with MAE ~0.2-0.3 eV (materials project benchmark).

#### Crystal Graph Convolutional Neural Network (CGCNN)

The standard architecture for materials property prediction:

- **Nodes**: Atom types, group, period, electronegativity, atomic radius
- **Edges**: Bond type, distance (within cutoff radius), periodic image offset
- **Message passing**: Standard GNN with periodic boundary awareness

**Key adaptation for periodicity**: Edges must account for periodic images of the unit cell. Each atom connects not just to atoms in the same unit cell but to their periodic copies in neighboring cells.

### Generative Design for Materials

Inverse design: given target properties, generate a crystal structure that achieves them.

#### Approaches

**1. Composition-based generation**:
- Generate elemental composition (e.g., LiCoO₂, LiFePO₄)
- Predict whether stable structure exists for that composition
- Use DFT or surrogate to find the best structure

**2. Crystal structure generation**:
- Generate unit cell parameters (a, b, c, α, β, γ)
- Generate space group and atomic positions
- Requires explicit enforcement of space group constraints

**3. Diffusion models for crystals**:
- **CDVAE (Crystal Diffusion VAE)**: Variational autoencoder with equivariant diffusion decoder for periodic structures
- **DiffCSP**: Diffusion model for crystal structure prediction — generates atom positions conditioned on composition
- **CrystalDiff**: Diffusion on periodic 3D space with space group constraints

#### Key constraint: Space group symmetry

Not all arrangements of atoms are valid. They must belong to one of 230 space groups (symmetry combinations). Generative models must either:
- **Enforce during generation**: Generate within a space group basis
- **Check after generation**: Validate and reject invalid structures

CDVAE handles this by encoding the unit cell representation with periodic boundary equivariance — the generation process respects translational symmetry by construction.

## Key Equations

### Formation Energy from GNN Surrogate

$$\hat{E}_f(\mathcal{C}) = \text{GNN}_\theta(\mathcal{C})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **𝒞** is the crystal graph — atoms as nodes (with atomic features), bonds as edges (with distance and direction). **GNN_θ** is a graph neural network with learned parameters **θ** that reads the crystal graph and outputs a scalar prediction **Ê_f** — the predicted formation energy. This surrogate replaces a DFT calculation that would take hours with a forward pass that takes milliseconds, enabling screening millions of candidate materials.

where $\mathcal{C}$ is the crystal graph and $\hat{E}_f$ is the predicted formation energy. Training objective:

$$\mathcal{L} = \|\hat{E}_f(\mathcal{C}) - E_f^{\text{DFT}}(\mathcal{C})\|^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The training loss is simple mean squared error between the GNN's prediction **Ê_f(𝒞)** and the ground truth DFT value **E_f^DFT(𝒞)**. For each crystal in the training set, run it through the GNN, compute the squared error versus the expensive DFT result, and back-propagate. After training on thousands of DFT-computed crystals, the GNN learns to predict formation energy in milliseconds with accuracy close to DFT (~0.1 eV/atom MAE on the Materials Project benchmark).

### Active Learning Acquisition Function (GNoME)

GNoME uses an ensemble of GNNs. The acquisition function for selecting candidates for DFT validation:

$$a(\mathcal{C}) = \mu(\mathcal{C}) - \sigma(\mathcal{C})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This acquisition function scores how worth testing a candidate crystal **𝒞** is. **μ(𝒞)** is the mean formation energy predicted by an ensemble of GNNs — lower is more negative = more stable. **σ(𝒞)** is the standard deviation across ensemble members — high σ means the models disagree = more uncertain. Subtracting σ rewards both predicted stability (low μ) and uncertainty (high σ, the model hasn't seen anything like this). The tradeoff: exploit crystals predicted to be stable (low μ) vs. explore uncertain ones (high σ) that might be even better.

where $\mu$ is the mean ensemble prediction (predicted stability) and $\sigma$ is the ensemble variance (uncertainty). This balances exploitation (low $\mu$ = predicted stable) with exploration (high $\sigma$ = uncertain).

Alternatively, expected improvement:

$$a_{\text{EI}}(\mathcal{C}) = \mathbb{E}[\max(E_f^* - \hat{E}_f(\mathcal{C}), 0)]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **E_f*** is the best (most negative) formation energy found so far — the current champion. **Ê_f(𝒞)** is the predicted energy of the new candidate. **max(E_f* − Ê_f(𝒞), 0)** is the "improvement" over the current best — positive if the new crystal might beat it, zero if it can't. Taking the expectation **E[...]** over the predicted distribution (using the GNN ensemble uncertainty) gives the expected improvement — how much we'd gain in expectation by running the DFT calculation. This naturally balances exploration: very uncertain predictions have a high tail probability of being excellent.

where $E_f^*$ is the current best formation energy.

### Crystal Diffusion (CDVAE)

Forward diffusion adds noise to atomic coordinates $x$ within the unit cell:

$$q(x_t | x_0) = \mathcal{N}(x_t; \alpha_t x_0, \sigma_t^2 I)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **x₀** is the original atomic coordinates in the unit cell (the real crystal). **x_t** is the noisy version at diffusion step **t**. **α_t** controls the signal remaining: **α_t x₀** is the scaled true structure. **σ_t²** controls the noise variance added: **σ_t² I** adds isotropic Gaussian noise in all coordinate directions. At early steps **t** ≈ 1, **α_t** is large (mostly signal). At late steps **t** ≈ T, **α_t** is small (mostly noise). The forward process **q(x_t | x₀)** gradually destroys structure; the reverse process learns to rebuild it.

The denoising network $\epsilon_\theta$ predicts the noise added, conditioned on atom types and composition:

$$\mathcal{L} = \mathbb{E}_{t, \epsilon} \left[ \|\epsilon - \epsilon_\theta(x_t, t, \text{composition})\|^2 \cdot w(t) \right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **ε** is the noise that was added to go from **x₀** to **x_t**. **ε_θ(x_t, t, composition)** is the network's prediction of that noise — conditioned on the noisy structure **x_t**, the diffusion step **t**, and the chemical composition (which element types are present, in what ratio). **‖ε − ε_θ‖²** is the squared noise prediction error. **w(t)** reweights different steps — often upweighting late steps where noise structure is subtlest. Training this loss teaches the network to denoise; at generation time, start from random positions and iteratively denoise toward a stable crystal structure.

where $w(t)$ weights different noise levels.

## Code Implementation

### Crystal Graph Neural Network for Property Prediction

This implements a CGCNN-style model for predicting formation energy from crystal structure graphs.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class CrystalGraphConv(nn.Module):
    """
    Crystal Graph Convolutional Layer with periodic boundary awareness.

    Processes edges between atoms within a cutoff radius, including
    edges to periodic images of neighbors in adjacent unit cells.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.message_linear = nn.Linear(in_dim * 2 + 7, out_dim)  # 7 edge features
        self.update_linear = nn.Linear(in_dim + out_dim, out_dim)

    def forward(self, x, edge_index, edge_attr, num_cells):
        """
        x: (N, in_dim) — node features, N = atoms in unit cell * num_cells
        edge_index: (2, E) — edges (with periodic images)
        edge_attr: (E, 7) — edge features (distance, cell offset, etc.)
        """
        src, dst = edge_index
        h_src = x[src]
        h_dst = x[dst]

        # Message: phi(h_i, h_j, e_ij)
        messages = self.message_linear(
            torch.cat([h_src, h_dst, edge_attr], dim=-1)
        )

        # Aggregate messages per node (sum over neighbors)
        aggr = torch.zeros(x.size(0), messages.size(-1), device=x.device)
        aggr.index_add_(0, dst, messages)

        # Update
        h_new = self.update_linear(torch.cat([x, F.relu(aggr)], dim=-1))
        return F.relu(h_new)


class CrystalPropertyPredictor(nn.Module):
    """
    CGCNN-style model for predicting material properties.

    Predicts formation energy (eV/atom) and optionally band gap (eV)
    from crystal structure graphs.
    """

    def __init__(
        self,
        node_dim: int = 9,       # atom features (atomic number, group, period, etc.)
        edge_dim: int = 7,       # edge features (distance, offset vector, etc.)
        hidden_dim: int = 64,
        num_layers: int = 3,
    ):
        super().__init__()
        self.atom_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)

        self.convs = nn.ModuleList([
            CrystalGraphConv(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # formation energy + band gap
        )

    def forward(self, x, edge_index, edge_attr, batch):
        """
        x: (total_atoms, node_dim)
        edge_index: (2, total_edges)
        edge_attr: (total_edges, edge_dim)
        batch: (total_atoms,) — maps atoms to crystal in batch
        """
        h = F.relu(self.atom_embed(x))

        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)
            h = F.dropout(h, p=0.1, training=self.training)

        # Crystal-level readout: mean pooling per crystal
        num_crystals = batch.max().item() + 1
        h_crystal = torch.zeros(num_crystals, h.size(-1), device=h.device)
        h_crystal.index_add_(0, batch, h)
        counts = torch.bincount(batch).float().unsqueeze(-1)
        h_crystal = h_crystal / counts

        return self.readout(h_crystal)  # (num_crystals, 2) — formation_energy, band_gap


# --- Utility: Build crystal graph from unit cell ---
def build_crystal_graph(
    positions: np.ndarray,      # (N, 3) fractional coordinates
    atom_types: np.ndarray,     # (N,) atomic numbers
    lattice: np.ndarray,        # (3, 3) lattice vectors
    cutoff: float = 5.0,        # Å cutoff radius
) -> tuple:
    """
    Build a crystal graph with periodic boundary conditions.

    Returns node features, edge_index, edge_attr for CGCNN.
    This is a simplified version — production code uses
    pymatgen or ASE for neighbor finding.
    """
    N = len(atom_types)

    # One-hot atomic number features (simplified)
    node_features = np.eye(92)[atom_types]  # (N, 92)

    # Simplified neighbor finding with periodic images
    # In practice: use pymatgen's get_neighbors or ase.neighborlist
    frac_to_cart = lattice.T  # (3, 3)
    cart_pos = positions @ frac_to_cart  # (N, 3)

    edge_index = []
    edge_attr = []

    # Check neighbors in 3x3x3 supercell (images -1, 0, 1)
    for i in range(N):
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    if di == 0 and dj == 0 and dk == 0:
                        continue
                    offset = np.array([di, dj, dk])
                    j_pos_frac = positions + offset
                    j_pos_cart = j_pos_frac @ frac_to_cart

                    for j in range(N):
                        dist = np.linalg.norm(cart_pos[i] - j_pos_cart[j])
                        if dist < cutoff and dist > 1e-6:
                            edge_index.append([i, j])
                            edge_attr.append([
                                dist,
                                offset[0], offset[1], offset[2],
                                np.cos(2 * np.pi * offset[0]),
                                np.cos(2 * np.pi * offset[1]),
                                np.cos(2 * np.pi * offset[2]),
                            ])

    return (
        torch.tensor(node_features, dtype=torch.float32),
        torch.tensor(edge_index, dtype=torch.long).T,
        torch.tensor(edge_attr, dtype=torch.float32),
    )


# --- Usage ---
# model = CrystalPropertyPredictor(node_dim=92, edge_dim=7)
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
#
# for epoch in range(200):
#     for batch in dataloader:
#         x, edge_idx, edge_attr, batch_idx, targets = batch
#         preds = model(x, edge_idx, edge_attr, batch_idx)
#         loss = F.mse_loss(preds, targets)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
```

## Interview Angle

- **"What is GNoME and what did it achieve?"** — Google DeepMind's Graph Networks for Materials Exploration. It discovered 2.2M new crystal structures (52K novel lithium-ion conductors) by combining GNN surrogate models for property prediction with active learning and DFT validation. 380K+ predicted to be stable under current constraints.

- **"How is crystal structure prediction different from protein folding?"** — CSP has more degrees of freedom: periodic boundary conditions (unit cell repeats infinitely), variable unit cell parameters, 230 space groups to choose from, and 90+ naturally occurring elements. Protein folding is a finite isolated system with 20 building blocks and no enforced symmetries.

- **"Why are GNNs well-suited for materials property prediction?"** — Crystal structures are naturally graphs (atoms as nodes, bonds as edges with periodic boundary conditions). GNNs capture local atomic environments through message passing, which determines most material properties. The periodic boundary challenge is handled by building edges to neighbor atoms in adjacent unit cell copies.

- **"What is the role of active learning in materials discovery?"** — DFT calculations are expensive (hours per structure). A GNN surrogate can predict properties in milliseconds. Active learning selects which candidate structures to validate with DFT — those predicted to be most interesting (exploitation) or those the model is most uncertain about (exploration). This iterative loop expands known stable materials efficiently.

- **"How do you handle periodic boundary conditions in a GNN?"** — When building the graph, each atom connects not just to atoms in the same unit cell but to their periodic copies in neighboring unit cells (typically a 3x3x3 supercell). Edge features encode the periodic image offset so the model understands which copy the neighbor belongs to.

## Common Follow-Up Questions

1. How do you validate that a predicted crystal structure is experimentally synthesizable?
2. What is the convex hull stability analysis and how does it relate to formation energy prediction?
3. How does space group symmetry constrain crystal generation, and how do models like CDVAE handle it?
4. What's the difference between composition-based and structure-based materials discovery?
5. How do you transfer a materials property model trained on one class (oxides) to another (chalcogenides)?

## Common Mistakes

- **Treating crystal structure prediction as a single-structure problem.** A given composition can have multiple polymorphs (different crystal structures). Always predict the ground state structure (lowest formation energy) and check against competing phases.
- **Ignoring the convex hull.** A material with negative formation energy may still be unstable if there exists a decomposition pathway into other phases with even lower total energy. The convex hull analysis finds the set of thermodynamically stable compositions.
- **Using insufficient cutoff radius for neighbor graphs.** In crystals, interactions extend beyond nearest neighbors. A cutoff radius of 3-4 Å is often too small for accurate property prediction. 5-8 Å is standard for formation energy.
- **Not accounting for element substitutions.** A model trained on known compounds may not generalize to novel element combinations. Use element-agnostic features (group, period, electronegativity) rather than one-hot atomic numbers.
- **Confusing metastability with instability.** Some practically important materials (diamond, many high-temperature superconductors) are metastable — not the ground state but kinetically trapped. A good discovery pipeline identifies both stable and useful metastable materials.

## Connections

- **→ [Scientific ML Foundations](scientific-ml-foundations.md)**: GNNs for crystals and periodic equivariance are built on geometric deep learning.
- **→ [Protein Structure Prediction](protein-structure-prediction.md)**: CSP is the materials analog of protein folding — compare methods and challenges.
- **→ [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md)**: Generative design methods (diffusion, VAE) are shared between molecular and materials discovery.
- **→ [Graph Neural Networks](../architectures/graph-neural-networks.md)**: CGCNN and crystal GNNs extend standard message passing to periodic systems.

## Where to Go Next

- Explore [Scientific ML Foundations](scientific-ml-foundations.md) for the architectural principles underlying materials models.
- Compare with [Protein Structure Prediction](protein-structure-prediction.md) to understand the analogies between CSP and protein folding.
- Study [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md) for shared generative methods.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes crystal structure prediction harder than protein folding?", "options": ["Crystals are smaller and harder to image", "CSP requires predicting unit cell parameters, space group symmetries, and atom positions with periodic boundary conditions, giving more degrees of freedom", "There are more known proteins than known crystal structures", "Crystal structures cannot be validated experimentally"], "correct": 1, "explanation": "CSP has additional degrees of freedom: periodic boundary conditions (unit cell repeats infinitely), variable unit cell size/shape (6 lattice parameters), 230 space groups, and 90+ elements. Protein folding is a finite isolated system with 20 amino acids."}, {"question": "How did GNoME achieve its discovery of 2.2 million new crystal structures?", "options": ["By training a single large transformer on all known materials", "By combining GNN surrogate models for fast property prediction with active learning and DFT validation in an iterative loop", "By accelerating DFT calculations with GPU hardware", "By using reinforcement learning to navigate the space of element combinations"], "correct": 1, "explanation": "GNoME uses an active learning loop: a GNN predicts formation energy for millions of candidate structures, DFT validates the most promising or uncertain ones, and the GNN retrains on the new data. This iterative expansion efficiently covers the combinatorial space."}, {"question": "Why is the convex hull important in materials discovery?", "options": ["It determines the crystal structure type (cubic, hexagonal, etc.)", "It identifies which compositions are thermodynamically stable by showing the lowest-energy combination of phases at each composition", "It predicts the band gap of a material", "It determines the optimal synthesis temperature"], "correct": 1, "explanation": "A material with negative formation energy may still decompose into other phases with even lower total energy. The convex hull finds the set of compositions where no decomposition is possible \u2014 these are the thermodynamically stable phases."}, {"question": "How does a crystal GNN handle periodic boundary conditions differently from a standard molecular GNN?", "options": ["It ignores atoms outside the unit cell", "It builds edges to atoms in adjacent unit cells (periodic images) within a cutoff radius and encodes the image offset in edge features", "It uses 3D convolutions instead of graph convolutions", "It averages properties over all unit cell copies"], "correct": 1, "explanation": "In a crystal GNN, each atom connects to neighbors in the same unit cell AND to their periodic copies in adjacent cells (typically within a 3\u00d73\u00d73 supercell). Edge features encode which periodic image the neighbor belongs to, so the model understands periodicity."}, {"question": "What is the difference between composition-based and structure-based generative design for materials?", "options": ["Composition-based generates ratios of elements; structure-based generates the full 3D arrangement", "Composition-based uses only element types; structure-based generates unit cell and atom coordinates", "Composition-based is faster; structure-based is more accurate", "All of the above"], "correct": 3, "explanation": "Composition-based generation predicts whether a stable structure exists for a given element combination, which is faster but less specific. Structure-based generation produces full crystal geometries (unit cell + atom positions + space group), which is more informative but computationally harder."}]'></div>

<div class="flashcard-deck" data-deck-id="materials-discovery" data-cards='[
  {"front": "What makes crystal structure prediction harder than protein folding?", "back": "CSP has periodic boundary conditions, variable unit cell parameters, 230 space groups, and 90+ elements, giving many more degrees of freedom than protein folding."},
  {"front": "How did GNoME achieve its discovery of 2.2 million new crystal structures?", "back": "By combining GNN surrogate models for fast property prediction with active learning and DFT validation in an iterative loop."},
  {"front": "Why is the convex hull important in materials discovery?", "back": "It identifies which compositions are thermodynamically stable by showing the lowest-energy combination of phases at each composition."},
  {"front": "How do you handle periodic boundary conditions in a GNN for crystals?", "back": "Each atom connects to periodic copies in neighboring unit cells (typically a 3x3x3 supercell), with edge features encoding the periodic image offset."},
  {"front": "What is the difference between formation energy and convex hull stability?", "back": "A material with negative formation energy may still decompose into other phases with even lower total energy. Convex hull analysis finds the truly stable compositions."},
  {"front": "What are the three approaches to generative design for materials?", "back": "Composition-based generation, crystal structure generation (unit cell plus space group plus positions), and diffusion models for crystals like CDVAE and DiffCSP."},
  {"front": "What is the key innovation of CDVAE for crystal generation?", "back": "It encodes unit cell representation with periodic boundary equivariance, ensuring the generation process respects translational symmetry by construction."}
]'></div>

## Sources

- Merchant, A. et al. (2023). "Scaling deep learning for materials discovery." *Nature*. — GNoME paper describing the discovery of 2.2M crystal structures.
- Xie, T. & Grossman, J. C. (2018). "Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties." *Physical Review Letters*. — CGCNN architecture.
- Jiao, R. et al. (2024). "DiffCSP: Crystal Structure Prediction via Diffusion." *ICLR*. — Diffusion model for CSP.
- Hoffmann, N. et al. (2024). "Crystal Diffusion Variational Autoencoder for Periodic Material Generation." *ICLR*. — CDVAE for generative materials design.
- Sun, W. et al. (2016). "The thermodynamic scale of inorganic crystalline metastability." *Science Advances*. — Convex hull analysis framework.
- Jain, A. et al. (2013). "Commentary: The Materials Project: A materials genome approach to accelerating materials innovation." *APL Materials*. — The Materials Project database.

