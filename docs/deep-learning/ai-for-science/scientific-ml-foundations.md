---
title: "Scientific ML Foundations"
tags:
  - deep-learning
  - ai-for-science
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Scientific ML Foundations

## TL;DR

Scientific ML is what you use when your data comes from physics, chemistry, or biology instead of the internet. Three things make it different: your data has built-in symmetries (rotation, translation doesn't change the physics), your labels are expensive (simulations and experiments cost time and money), and your datasets are small. The key architectural building blocks are GNNs (for molecules and materials), SE(3)-equivariant networks (for 3D structures), and transformer variants like Evoformer (for proteins). Unlike standard deep learning, you often need to incorporate physical constraints directly into the architecture or loss function rather than learning them from data.

## Intuition

Standard deep learning assumes your data lives on a grid (images) or a sequence (text). Scientific data doesn't — a molecule is a graph, a protein is a 3D point cloud, a crystal is a periodic structure with symmetries. If you train a regular CNN on molecular coordinates, rotating the molecule changes the pixel values even though the molecule is the same. That's wrong. The model needs to understand that certain transformations don't change the underlying physics.

This is the defining challenge of scientific ML: building architectures that respect the symmetries and invariances of physical systems. You encode physics into the architecture (equivariant layers), the loss function (physics-informed losses), or both.

## What Makes Scientific ML Different

### Physics-Informed Constraints

In standard ML, the only constraint is the data distribution. In scientific ML, you often have known physical laws that predictions must satisfy. Conservation of energy, Newton's laws, the Schrödinger equation — these aren't suggestions, they're hard constraints.

**Approaches**:
- **Hard constraints**: Build physical laws directly into the architecture (equivariant layers guarantee rotational symmetry).
- **Soft constraints**: Add physics-based loss terms that penalize violations (e.g., penalize energy non-conservation).
- **Hybrid**: Use a neural network to model unknown physics, with a physics-based simulator for known dynamics.

### Equivariance and Invariance

A function $f$ is **equivariant** to a transformation $g$ if applying $g$ to the input is equivalent to applying $g$ to the output:

$$f(g \cdot x) = g \cdot f(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **g** is a transformation (like a 3D rotation). **x** is the input (say, a molecule's coordinates). **f** is the model. Equivariance says: if you rotate the input **g·x** and then apply **f**, you get the same result as applying **f** first and then rotating **g·f(x)**. Order doesn't matter — the model's output rotates consistently with the input. This is what you want for force predictions in molecular dynamics: rotate the molecule, the predicted forces should rotate the same way.

A function is **invariant** if the output doesn't change:

$$f(g \cdot x) = f(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Invariance is the simpler version: rotating the input **g·x** gives the exact same output **f(x)** — the rotation disappears completely. This is what you want for scalar properties like energy or toxicity: the molecule's energy doesn't change if you rotate it in space. Invariance is a special case of equivariance where **g** acts trivially on the output (multiplies by 1). Most property prediction models are invariant; force prediction models must be equivariant.

**SE(3) equivariance** means the model respects rotation and translation: rotate the input molecule, get rotated predictions. This is crucial for 3D molecular data where the absolute coordinate system is arbitrary.

### Data Characteristics

| Property | Standard ML | Scientific ML |
|----------|-------------|--------------|
| Dataset size | Millions-billions | Hundreds-thousands |
| Label cost | Cheap (crowdsourcing, logs) | Expensive (DFT, MD, wet lab) |
| Noise level | Moderate | High (experimental error) |
| Symmetries | Optional | Required (physics) |
| Baseline | Random | Simple physics models |
| Interpretability | Nice to have | Essential (scientific insight) |

### Small Data Problem

Most scientific datasets have hundreds to thousands of labeled examples. DFT calculations for a single molecule take hours. A wet lab experiment takes days or weeks. This forces you to use self-supervised pretraining, transfer learning, and models with strong inductive biases.

## Key Architectural Building Blocks

### Graph Neural Networks for Molecules

Molecules are graphs: atoms are nodes, bonds are edges. GNNs apply message passing where each atom aggregates information from its neighbors. This captures local chemical environments naturally.

**Standard architecture for molecular property prediction**:

```text
Atom features + Bond features → GNN layers → Node representations → Readout → Molecular property
```

**Why GNNs work for molecules**: Chemical properties depend on local atomic environments (functional groups). GNNs naturally capture this through message passing in a fixed-radius neighborhood.

### SE(3)-Equivariant Networks

For 3D molecular data, you need the model to understand that rotating the molecule doesn't change its properties. Standard GNNs operating on 2D graphs don't capture 3D geometry. Equivariant networks operate on 3D coordinates with layers that guarantee equivariance.

**Key approaches**:
- **Tensor Field Networks**: Use spherical harmonics to build equivariant representations.
- **SE(3)-Transformers**: Attention-based architecture with equivariant key-query-value computations.
- **Equiformer**: Transformer architecture with full SE(3) equivariance using irreducible representations.
- **EGNN (Equivariant GNN)**: Simple message passing that operates on coordinates directly with an equivariant update.

**EGNN message passing** (simplest equivariant approach):

$$m_{ij} = \phi_e(h_i, h_j, \|x_i - x_j\|^2, e_{ij})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **m_{ij}** is the message atom **j** sends to atom **i**. It's computed by network **φ_e** from: atom **i**'s features **hᵢ**, atom **j**'s features **hⱼ**, the squared distance between them **‖xᵢ − xⱼ‖²** (a rotation-invariant scalar — no raw coordinates), and any bond features **e_{ij}**. Using squared distance instead of raw coordinates is the key trick that makes this equivariant: rotating the molecule changes **xᵢ** and **xⱼ** but not their distance, so the messages are rotation-invariant.

$$x_i' = x_i + \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} (x_i - x_j) \phi_x(m_{ij})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **xᵢ'** is the updated 3D coordinate of atom **i**. The update is a weighted sum of displacement vectors **xᵢ − xⱼ** — pointing from neighbor **j** toward **i** — each scaled by **φ_x(m_{ij})** (a scalar learned from the message). Crucially, these displacements are in the coordinate frame of the molecule, so rotating the whole molecule rotates each **xᵢ − xⱼ** the same way — making the coordinate update equivariant by construction. **|N(i)|** normalizes by the number of neighbors.

$$h_i' = \phi_h(h_i, \sum_{j \in \mathcal{N}(i)} m_{ij})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **hᵢ'** is the updated scalar feature vector for atom **i** (things like element type, charge, hybridization). Network **φ_h** takes the atom's current features **hᵢ** and the sum of all incoming messages from neighbors **Σ m_{ij}**, and produces the new features. Because messages **m_{ij}** only contain scalar quantities (distances, not raw coordinates), this update is rotation-invariant. The three equations together — message, position update, feature update — define one full EGNN layer.

where $x_i$ are 3D coordinates, $h_i$ are node features, and the coordinate update $x_i'$ is guaranteed to be equivariant because it only depends on relative positions.

### Evoformer

The Evoformer is the architectural backbone of AlphaFold2. It processes two simultaneous representations: a multiple sequence alignment (MSA) representation and a pair representation (residue-residue distances). The two tracks communicate through attention mechanisms.

**Key innovation**: **Triangle multiplicative updates** — updating the pair representation based on geometric consistency between residue triplets. If residue A is close to B and B is close to C, then A should be close to C. This enforces the geometric constraints of 3D structure.

### Geometric Deep Learning

A unifying framework by Bronstein et al. that describes how to build neural networks for different data geometries:

| Geometry | Data Type | Architecture |
|----------|-----------|-------------|
| Euclidean grid | Images | CNN |
| Sequence | Text | Transformer, RNN |
| Graph | Molecules, social nets | GNN |
| 3D point cloud | Protein structures, LiDAR | PointNet, equivariant nets |
| Manifold | Mesh surfaces | Geodesic CNN |
| Symmetric space | Crystals, periodic systems | Lattice GNN |

The key insight: the symmetries of your data space determine the right architectural inductive biases.

## Learning Paradigms

### Supervised Learning

Directly predict properties from molecular structures. Works well when labels are available. The challenge is label scarcity — most scientific datasets have fewer than 100K labeled examples.

**Examples**: Predict solubility, toxicity, binding affinity from molecular graph.

### Self-Supervised Learning (Protein LMs)

Pretrain on large unlabeled datasets, fine-tune on small labeled sets. This is the dominant paradigm for protein modeling.

**Protein language models** treat amino acid sequences as text and train with masked language modeling:
- **ESM (Evolutionary Scale Modeling)**: Masked language modeling on 250M protein sequences. 15B parameters in the largest variant.
- **ProtBERT**: BERT-style pretraining on protein sequences.

Why it works: protein sequences encode evolutionary information. Masked LM learns the grammar of protein sequences — which amino acids co-occur, which substitutions are tolerated.

### Generative Learning

Generative models learn the distribution of molecular structures and can generate novel candidates:
- **Diffusion models**: Learn to denoise random noise into valid molecular structures (used in RFdiffusion, ProteinMPNN).
- **VAEs**: Encode molecules into a latent space, decode to generate new ones.
- **Flow-based models**: Invertible transformations between noise and molecular structures.

### Simulation-Based Learning

Learn surrogate models that approximate expensive simulations (DFT, MD, weather models):
- **Neural force fields**: Learn potential energy surfaces from DFT trajectories.
- **ML interatomic potentials**: Replace classical force fields with learned energy functions.
- **Learned simulators**: Neural networks that predict the next state of a physical system.

## Code Implementation

### Message-Passing GNN for Molecular Property Prediction

This implements a simple MPNN for predicting molecular properties from graph structure.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import global_mean_pool

class MPNNLayer(nn.Module):
    """Message Passing Neural Network layer for molecular graphs."""

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 0):
        super().__init__()
        self.message_net = nn.Sequential(
            nn.Linear(2 * in_dim + edge_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.update_net = nn.GRUCell(out_dim, in_dim)

    def forward(self, x, edge_index, edge_attr=None):
        """
        x: (N, in_dim) — node features
        edge_index: (2, E) — edges
        edge_attr: (E, edge_dim) — optional edge features
        """
        N = x.size(0)
        src, dst = edge_index  # source → destination

        # Message: phi(h_i, h_j, e_ij)
        h_src = x[src]
        h_dst = x[dst]
        message_inputs = [h_src, h_dst]
        if edge_attr is not None:
            message_inputs.append(edge_attr)

        messages = self.message_net(torch.cat(message_inputs, dim=-1))

        # Aggregate: sum messages per destination node
        aggr = torch.zeros(N, messages.size(-1), device=x.device)
        aggr.index_add_(0, dst, messages)

        # Update: GRU-style update
        return self.update_net(aggr, x)


class MolecularPropertyPredictor(nn.Module):
    """MPNN for molecular property prediction with graph-level readout."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim) if edge_dim > 0 else None

        self.layers = nn.ModuleList([
            MPNNLayer(hidden_dim, hidden_dim, hidden_dim if edge_dim > 0 else 0)
            for _ in range(num_layers)
        ])

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Single property prediction
        )

    def forward(self, data: Data) -> torch.Tensor:
        """data: torch_geometric Data object with x, edge_index, edge_attr, batch."""
        x = self.node_embed(data.x)

        edge_attr = None
        if self.edge_embed is not None and data.edge_attr is not None:
            edge_attr = self.edge_embed(data.edge_attr)

        for layer in self.layers:
            x = layer(x, data.edge_index, edge_attr)

        # Graph-level readout
        h_graph = global_mean_pool(x, data.batch)
        return self.readout(h_graph).squeeze(-1)
```

### Training Loop

```python
def train_epoch(model, optimizer, loader, device="cuda"):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(batch)
        loss = F.mse_loss(pred, batch.y)  # regression

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


# Example usage:
# model = MolecularPropertyPredictor(node_dim=9, edge_dim=3)
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# for epoch in range(100):
#     loss = train_epoch(model, optimizer, train_loader)
#     print(f"Epoch {epoch}: loss = {loss:.4f}")
```

## Interview Angle

- **"What makes scientific ML fundamentally different from standard deep learning?"** — Three things: data is scarce and expensive to label, physics imposes hard constraints (symmetries, conservation laws) that the model must respect, and the data is non-Euclidean (graphs, 3D point clouds, periodic structures). This forces you to use architectures with strong inductive biases rather than generic transformers.

- **"What is SE(3) equivariance and why does it matter for molecular ML?"** — SE(3) equivariance means the model's predictions rotate and translate correctly when the input is rotated or translated. It matters because molecular properties don't depend on the absolute coordinate system — a molecule rotated in space is the same molecule. Models without equivariance waste capacity learning this invariance from data.

- **"How does Evoformer enforce geometric consistency in protein structure prediction?"** — Through triangle multiplicative updates: if residue A is close to B and B is close to C, then A should be close to C. This is a geometric constraint that comes from the triangle inequality in 3D space. The Evoformer updates the pair representation to satisfy these consistency constraints across all residue triplets.

- **"Why are GNNs the natural architecture for molecular data?"** — Molecules are graphs: atoms are nodes, bonds are edges. GNNs respect this structure through message passing — each atom aggregates information from its local neighborhood. This captures the locality of chemical interactions: a functional group's effect on molecular properties is mediated through the bond network.

- **"What is geometric deep learning?"** — A framework that builds neural network architectures based on the symmetries of the data space. The choice of architecture (CNN, GNN, Transformer, equivariant net) is determined by the geometry of the data (grid, graph, sequence, manifold). The core principle: encode the symmetries of your data into the architecture rather than learning them from data.

## Common Follow-Up Questions

1. How do you handle periodic boundary conditions in crystal structure prediction?
2. When should you use soft physics constraints (loss terms) vs. hard constraints (architectural inductive biases)?
3. How do you evaluate whether a model has learned physically meaningful representations?
4. What's the role of pretrained protein language models in scientific ML — are they worth the compute cost?
5. How do you deal with multi-scale physics (different length and time scales) in a single model?

## Common Mistakes

- **Using standard architectures that ignore symmetries.** A plain MLP on atomic coordinates will fail because it treats rotated molecules as different inputs. Always use equivariant architectures for 3D data.
- **Training on datasets that aren't diverse enough.** Scientific datasets often cover limited chemical space. Models that work on QM9 (small organic molecules) fail on drug-like molecules (larger, more diverse). Always validate on out-of-distribution data.
- **Ignoring the cost of label generation.** DFT calculations for training data cost time and money. Plan your dataset size based on label budget, not just model capacity. Active learning to select informative molecules can reduce labels by 10x.
- **Treating scientific ML problems as standard regression.** A model that predicts energies with 1 kcal/mol MAE might still violate conservation of energy. Standard regression metrics don't capture physical consistency. Always validate physical constraints separately from accuracy.
- **Over-relying on self-supervised pretraining.** Protein LMs and molecular foundation models are powerful, but they encode biases from the training distribution. Fine-tuning on a narrow downstream task doesn't always remove these biases.

## Connections

- **→ [Protein Structure Prediction](protein-structure-prediction.md)**: Evoformer and equivariant architectures in action — the most visible success of scientific ML.
- **→ [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md)**: Generative models that build on GNN and equivariant backbones.
- **→ [Materials Discovery](materials-discovery.md)**: Crystal structure prediction and GNoME — applying scientific ML to periodic systems.
- **→ [Graph Neural Networks](../architectures/graph-neural-networks.md)**: The foundational architecture for molecular data.
- **→ [Autoencoders & VAEs](../architectures/autoencoders-vaes.md)**: Generative molecular modeling and latent space representations.

## Where to Go Next

- Continue to [Protein Structure Prediction](protein-structure-prediction.md) — the flagship application of scientific ML.
- Explore [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md) for generative approaches.
- Study [Materials Discovery](materials-discovery.md) for periodic systems and crystal structures.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does SE(3) equivariance guarantee about a model&apos;s predictions?", "options": ["Predictions are invariant to color changes in the input", "Rotating or translating the input produces an equivalently rotated or translated output", "Predictions are invariant to any transformation of the input", "The model can handle inputs of any size"], "correct": 1, "explanation": "SE(3) equivariance means the model is equivariant to rotations and translations. If you rotate a molecule by 90 degrees, the predicted forces also rotate by 90 degrees. This is crucial for 3D molecular data where the absolute coordinate system is arbitrary."}, {"question": "Why are GNNs a natural choice for molecular property prediction?", "options": ["Because GNNs are faster than CNNs for small datasets", "Because molecules are naturally represented as graphs where atoms are nodes and bonds are edges, and GNNs respect this structure", "Because GNNs guarantee SE(3) equivariance by default", "Because GNNs require fewer parameters than transformers"], "correct": 1, "explanation": "Molecules are graphs. GNNs capture local chemical environments through message passing along the bond network, which directly corresponds to how chemical interactions work."}, {"question": "What is the key innovation of the Evoformer architecture used in AlphaFold2?", "options": ["It uses a single transformer with 96 attention heads", "It processes MSA and pair representations simultaneously with triangle multiplicative updates that enforce geometric consistency", "It is the first architecture to use attention for protein sequences", "It uses diffusion models for protein structure generation"], "correct": 1, "explanation": "Evoformer simultaneously updates a multiple sequence alignment (MSA) representation and a pair representation (residue distances). The triangle multiplicative updates enforce geometric consistency: if residue A is close to B and B is close to C, then A must be close to C."}, {"question": "What is the main challenge of the &apos;small data problem&apos; in scientific ML?", "options": ["Small datasets cause overfitting even with strong regularization", "Scientific datasets typically have hundreds to thousands of labeled examples because labels require expensive simulations or experiments", "Small datasets cannot be split into train/val/test sets", "Small datasets prevent the use of deep learning entirely"], "correct": 1, "explanation": "Labels in science are expensive. A single DFT calculation takes hours; a wet lab experiment takes days or weeks. Most scientific datasets have hundreds to thousands of labeled examples, forcing the use of strong inductive biases and self-supervised pretraining."}, {"question": "What distinguishes geometric deep learning from standard deep learning approaches?", "options": ["Geometric deep learning only works with 3D data", "It provides a framework for building architectures based on the symmetries and geometry of the data space", "It always uses attention mechanisms", "It replaces all convolutions with graph operations"], "correct": 1, "explanation": "Geometric deep learning unifies architectures across data types by recognizing that the choice of architecture should be determined by the symmetries of the data: CNNs for grids, GNNs for graphs, equivariant nets for 3D point clouds, etc."}]'></div>

<div class="flashcard-deck" data-deck-id="scientific-ml-foundations" data-cards='[
  {"front": "What does SE(3) equivariance guarantee about a model predictions?", "back": "Rotating or translating the input produces an equivalently rotated or translated output. The model predictions move consistently with the input transformation."},
  {"front": "Why are GNNs a natural choice for molecular property prediction?", "back": "Molecules are naturally represented as graphs where atoms are nodes and bonds are edges. GNNs capture local chemical environments through message passing along the bond network."},
  {"front": "What is the key innovation of the Evoformer architecture?", "back": "It processes MSA and pair representations simultaneously with triangle multiplicative updates that enforce geometric consistency in 3D space."},
  {"front": "What is the difference between equivariance and invariance?", "back": "Equivariance means applying a transformation to the input applies the same transformation to the output. Invariance means the output does not change regardless of input transformation."},
  {"front": "What makes scientific ML different from standard deep learning?", "back": "Data is scarce and expensive to label, physics imposes hard constraints like symmetries and conservation laws, and data is non-Euclidean such as graphs and 3D point clouds."},
  {"front": "What is the small data problem in scientific ML?", "back": "Most scientific datasets have hundreds to thousands of labeled examples because DFT calculations and experiments are expensive, forcing reliance on strong inductive biases and self-supervised pretraining."},
  {"front": "What are the three approaches to physics-informed constraints?", "back": "Hard constraints build physical laws into the architecture, soft constraints add physics-based loss terms, and hybrid uses a neural network for unknown physics with a simulator for known dynamics."}
]'></div>

## Sources

- Bronstein, M. et al. (2021). "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." — The definitive framework for symmetry-based architecture design.
- Gilmer, J. et al. (2017). "Neural Message Passing for Quantum Chemistry." *ICML*. — MPNN framework for molecular property prediction.
- Thomas, N. et al. (2018). "Tensor Field Networks: Rotation- and Translation-Equivariant Neural Networks for 3D Point Clouds." — Foundational work on SE(3)-equivariant networks.
- Jumper, J. et al. (2021). "Highly accurate protein structure prediction with AlphaFold." *Nature*. — Evoformer architecture details.
- Satorras, V. G. et al. (2021). "E(n) Equivariant Graph Neural Networks." *ICML*. — Simple, practical equivariant GNN.
- Rives, A. et al. (2021). "Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences." *PNAS*. — ESM protein language model.

