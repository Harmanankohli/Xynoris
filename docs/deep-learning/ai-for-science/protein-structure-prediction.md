---
title: "Protein Structure Prediction"
tags:
  - deep-learning
  - ai-for-science
  - protein-structure
  - alphafold
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Protein Structure Prediction

## TL;DR

Proteins fold into 3D structures determined by their amino acid sequence, and structure determines function. The protein folding problem — predict 3D structure from sequence — was a 50-year grand challenge solved by DeepMind's AlphaFold. AlphaFold2 uses an Evoformer architecture that processes evolutionary information (MSAs) and pairwise distances simultaneously, achieving near-experimental accuracy. AlphaFold3 extends this to protein complexes with a diffusion module. Protein language models (ESM, ESMFold) offer a faster alternative without explicit MSAs. Beyond prediction, de novo design (RFdiffusion, ProteinMPNN) generates novel proteins with desired functions. This has transformed drug discovery — structure-based drug design now starts with accurate predicted structures instead of waiting months for X-ray crystallography.

## Intuition

Levinthal's paradox from 1969: a protein with 100 amino acids has approximately $10^{47}$ possible conformations. If it sampled each at the fastest possible rate, folding would take longer than the age of the universe. Yet proteins fold in milliseconds. This means folding follows a directed pathway — a "folding funnel" — not random search.

The protein folding problem asks: given an amino acid sequence, can we predict the final folded structure? For 50 years, biologists used X-ray crystallography and NMR — each structure took months to years. AlphaFold changed this: it predicts a structure in minutes with accuracy comparable to experimental methods for most cases.

## How It Works

### The Protein Folding Problem

The problem has three variants:
- **Ab initio (physics-based)**: Simulate molecular dynamics with physics potentials. Computationally intractable for all but the smallest proteins.
- **Template-based**: Find homologous proteins with known structures, use them as templates. Works when homologs exist, fails for novel folds.
- **Deep learning**: Learn the mapping from sequence to structure directly from data. This is what AlphaFold does.

### AlphaFold Evolution

#### AlphaFold 1 (CASP13, 2018)

The first deep learning approach to win CASP. It used:
- **Distance prediction**: Predict pairwise residue distances from MSA co-evolution features.
- **Gradient descent on distances**: Fold using predicted distances as restraints — minimize a potential function that pulls residues to predicted distances.

Achieved top performance but structures were often incorrect in detail.

#### AlphaFold 2 (CASP14, 2020 — Nobel Prize 2024)

The breakthrough. Winner of CASP14 with atomic accuracy (GDT > 90 for most targets). Architecture:

**Evoformer** processes two tracks simultaneously:
- **MSA representation**: $N_{seq} \times N_{res} \times d_m$ — evolutionary information from homologous sequences.
- **Pair representation**: $N_{res} \times N_{res} \times d_p$ — predicted distances and angles between every residue pair.

The two tracks communicate through attention: MSA attention updates pair representation (co-evolution → structural constraints), and pair attention updates MSA representation (structural context → evolutionary filtering).

**Key innovation — Triangle multiplicative updates**: The pair representation must satisfy geometric consistency. If residue $i$ is close to $j$, and $j$ is close to $k$, then $i$ should be close to $k$. The triangle update enforces this:

$$z_{ij} \leftarrow z_{ij} + \text{MLP}(\sum_k \text{softmax}_k(\text{MLP}(z_{ik})) \odot \text{MLP}(z_{kj}))$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z_{ij}** is the pair representation — a vector encoding the predicted relationship between residues **i** and **j**. This update asks: "for every intermediate residue **k**, what does the path **i → k → j** suggest about **i** and **j**'s relationship?" The term **MLP(z_{ik})** is a projection of the **i-k** pair, **MLP(z_{kj})** is a projection of the **k-j** pair, and **⊙** multiplies them element-wise. **softmax_k** weights each intermediate residue's contribution. Summing over all **k** and passing through a final MLP gives the triangle update — enforcing the geometric consistency that if **i** is near **k** and **k** is near **j**, then **i** should be near **j**.

where $z_{ij}$ is the pair representation for residues $i, j$, and $\odot$ is element-wise multiplication. This is a discrete approximation of the triangle inequality in 3D space.

**Structure module**: Converts pair + MSA representations into 3D coordinates using iterative refinement with IPA (Invariant Point Attention) — attention that operates on 3D points and is invariant to global rotations/translations.

**Recycling**: The output structure is fed back as input for up to 8 recycling iterations, each refining the prediction.

#### AlphaFold 3 (2024 — Nobel Prize 2024)

Extends AlphaFold2 to predict structures of protein complexes with other molecules (DNA, RNA, ligands, ions, modified residues):

- **Pairformer**: Simplified Evoformer that only processes the pair representation (no separate MSA track — uses a single "token" representation for all molecule types).
- **Diffusion module**: Instead of direct coordinate prediction, AF3 uses a diffusion model that starts from random noise and denoises to the correct structure. This handles the multi-modal nature of complexes — multiple valid binding conformations.
- **Confidence metrics**: Predicts per-residue confidence (pLDDT) and per-structure confidence (pTM).

#### AlphaFold Server

Freely available web service for non-commercial research. No compute required — upload a sequence, get a structure. Democratized access to protein structure prediction globally.

### Protein Language Models

Protein LMs treat amino acid sequences as language, training with masked language modeling on millions of sequences.

**ESM (Evolutionary Scale Modeling)** — Meta's approach:
- Train a transformer with masked language modeling on ~250M protein sequences (UniRef).
- The model learns the "grammar" of proteins: which amino acids appear together, which substitutions preserve structure.
- Representations capture structure and function without explicit 3D training.

**ESMFold** — ESM with a structure prediction head:
- Folds proteins in seconds (vs. hours for AlphaFold).
- No MSA required — uses only sequence features.
- Less accurate than AlphaFold but much faster. Useful for high-throughput applications.

**ESM3** (2024) — Multi-modal protein language model:
- Trained on sequence, structure, and function simultaneously.
- Can generate functional proteins, design new structures, and predict effects of mutations.
- Generative capabilities: prompt with a desired function, generate sequence + structure.

**Key comparison**:

| Model | MSA Required | Speed | Accuracy | Architecture |
|-------|-------------|-------|----------|-------------|
| AlphaFold2 | Yes | Hours/fold | Best (GDT > 90) | Evoformer + IPA |
| AlphaFold3 | Yes | Hours/complex | Best for complexes | Pairformer + Diffusion |
| ESMFold | No | Seconds/fold | Good (GDT ~ 80) | ESM + folding head |
| ESM3 | No | Variable | Good | Multi-modal transformer |

### De Novo Protein Design

Instead of predicting structure from sequence, design starts from a desired structure (or function) and generates a sequence that folds into it.

#### RFdiffusion

Based on RoseTTAFold, adapted as a diffusion model for protein backbones:
1. Start with random 3D coordinates.
2. Iteratively denoise toward a protein backbone structure.
3. Condition on desired properties (symmetry, binding target, size).
4. Generate backbone coordinates, then use ProteinMPNN to design the sequence.

**Result**: Novel proteins not found in nature — enzymes, binders, and symmetric assemblies.

#### ProteinMPNN

Inverse protein folding: given a backbone structure, predict the amino acid sequence that folds into it.

Uses message passing on the protein graph (residue neighbors based on 3D distance). Trained to maximize sequence recovery — how often the predicted sequence matches the native sequence.

**Performance**: Recovers ~50% of native residues (vs. ~30% for physics-based methods). Generates sequences with higher expression and stability.

#### GENzyme

Generative models for enzyme design. Combines RFdiffusion backbone generation with ProteinMPNN sequence design, then screens for catalytic activity using docking and MD simulations.

### Impact on Drug Discovery

#### Structure-Based Drug Design

Before AlphaFold: determine protein structure via X-ray crystallography or cryo-EM (months to years, many proteins impossible to crystallize).

After AlphaFold: accurate predicted structures available in hours. This enables:
- **Virtual screening**: Dock millions of compounds against predicted structures.
- **Hit identification**: Find initial binding compounds.
- **Lead optimization**: Iteratively improve binding affinity using structural insights.

#### CDK20 Case Study

Cyclin-dependent kinase 20 — a target for hepatocellular carcinoma. No experimental structure existed. AlphaFold2 provided a high-confidence predicted structure. Researchers:
1. Used the AF2 structure for virtual screening against 10M compounds.
2. Identified 126 candidate inhibitors.
3. Tested top candidates in vitro — found 5 with sub-micromolar activity.
4. Used the AF2 structure for lead optimization.

**Result**: Novel CDK20 inhibitors discovered in 12 months using only computational predictions — no experimental structure needed.

## Key Equations

### AlphaFold2 Recycling

At recycling iteration $t$:

$$z^{(t+1)}, m^{(t+1)} = \text{Evoformer}(z^{(t)}, m^{(t)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z^(t)** is the pair representation at recycling iteration **t** — an N_res × N_res matrix where each cell holds information about how residue **i** and residue **j** relate to each other (predicted distance, angles). **m^(t)** is the MSA representation — evolutionary information from hundreds of homologous sequences. The Evoformer block takes both, lets them communicate through cross-attention, and outputs refined versions **z^(t+1)** and **m^(t+1)** with better-resolved structural relationships.

$$\text{structure}^{(t+1)} = \text{StructureModule}(z^{(t+1)}, m^{(t+1)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The Structure Module converts the abstract pair and MSA representations into actual 3D coordinates. **z^(t+1)** holds predicted inter-residue distances and angles; **m^(t+1)** holds per-residue evolutionary context. The module uses Invariant Point Attention (IPA) to place each residue's backbone frame in 3D space, then iteratively refines side chain positions. The output **structure^(t+1)** is a full 3D structure — backbone and side chains — which then gets fed back as **z^(t+1)** for the next recycling iteration.

where $z$ is the pair representation and $m$ is the MSA representation.

### Triangle Multiplicative Update

For pair update at position $(i, j)$:

$$z_{ij}' = z_{ij} + \text{MLP}\left( \sum_k a_{ik} \odot b_{kj} \right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z_{ij}'** is the updated pair representation for residues **i** and **j**. The update is a residual: add a correction to the existing **z_{ij}** based on all triangle paths through intermediate residues **k**. **a_{ik} ⊙ b_{kj}** is the element-wise product of the **i-k** and **k-j** pair projections — capturing "if the **i-k** relationship and **k-j** relationship are both strong in some direction, there should be a corresponding signal in **i-j**." Summing over all **k** and passing through a final MLP produces the correction.

$$a_{ik} = \text{MLP}(z_{ik}), \quad b_{kj} = \text{MLP}(z_{kj})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **a_{ik}** is a learned projection of pair representation **z_{ik}** (the relationship between residues **i** and intermediate **k**). **b_{kj}** is a learned projection of **z_{kj}** (the relationship between **k** and **j**). Both projections are computed by separate small MLPs with different learned weights, then combined with ⊙ (element-wise product) to create a signal about the triangle path **i → k → j**. This decomposition makes the update efficient — you compute projections once per pair and reuse them across all triangles they participate in.

This enforces geometric consistency: $z_{ij}$ is updated based on all paths $i \to k \to j$, weighted by attention.

### Structure Module IPA

The Invariant Point Attention operates on 3D points $T_i$ (rotation + translation of residue $i$):

$$\text{IPA}(Q, K, V, T) = \text{Attention}(Q, K, V) + \text{Attention}(T^{-1}_i Q, T^{-1}_j K, V)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    IPA combines standard sequence attention with 3D-aware point attention. The first term **Attention(Q, K, V)** is regular transformer attention operating on features — which residues attend to which based on biochemical context. The second term **Attention(T_i⁻¹ Q, T_j⁻¹ K, V)** transforms the queries **Q** and keys **K** into each residue's local 3D frame (**T_i** and **T_j** are the rotation+translation of residues **i** and **j**). Attention computed in local frames is invariant to the global rotation of the whole protein — **T_i⁻¹** and **T_j⁻¹** cancel global orientation. Together they let the network reason about both sequence distance and 3D proximity.

The second term is the "point attention" — it computes attention in a local frame that is invariant to global rotations.

### Diffusion Loss (AlphaFold3)

$$\mathcal{L} = \mathbb{E}_{t, \epsilon} \left[ \| \epsilon - \epsilon_\theta(\mathbf{x}_t, t) \|^2 \right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **x_t** is the true protein structure **x₀** corrupted with Gaussian noise **ε** at diffusion step **t**. Specifically, **x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε** where **ᾱ_t** (alpha-bar at step t) controls the signal-to-noise ratio — close to 1 early in diffusion (mostly signal), close to 0 at the end (mostly noise). The denoising network **ε_θ(x_t, t)** predicts what noise **ε** was added. The loss **‖ε − ε_θ(x_t, t)‖²** penalizes wrong noise predictions. This enables generation: start from pure noise **x_T ~ N(0, I)**, repeatedly apply **ε_θ** to subtract predicted noise, and gradually recover a physically valid protein structure **x₀**.

where $\mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$ is a noisy structure at diffusion step $t$.

## Code Implementation

### Protein Structure Prediction Pipeline (Conceptual)

This code demonstrates the conceptual pipeline — loading a sequence, predicting structure, and saving. Actual AlphaFold/ESM weights are available through their respective repositories.

```python
import torch
import requests
from typing import Optional
from io import StringIO

# --- Note: This is a conceptual pipeline showing the workflow. ---
# --- For actual predictions, use OpenFold (open-source AF2) or ESMFold. ---

class ProteinStructurePipeline:
    """
    Conceptual pipeline for protein structure prediction.

    Actual implementation would use:
    - OpenFold (open-source AlphaFold2): https://github.com/aqlaboratory/openfold
    - ESMFold: https://github.com/facebookresearch/esm
    """

    def __init__(self, model_type: str = "esmfold"):
        self.model_type = model_type

    def load_sequence(self, identifier: str) -> str:
        """Fetch a protein sequence from UniProt."""
        url = f"https://www.uniprot.org/uniprot/{identifier}.fasta"
        response = requests.get(url)
        fasta = response.text
        # Parse FASTA: skip header line, join sequence lines
        lines = fasta.strip().split("\n")
        return "".join(line.strip() for line in lines if not line.startswith(">"))

    def predict_structure(self, sequence: str) -> dict:
        """
        Predict protein structure from sequence.
        Placeholder — actual prediction requires model weights.

        Returns dict with:
        - coords: (N, 3) CA atom coordinates
        - plddt: (N,) per-residue confidence scores
        - pTM: overall model confidence
        """
        seq_len = len(sequence)
        dummy_coords = torch.randn(seq_len, 3)
        dummy_plddt = torch.rand(seq_len) * 100
        dummy_ptm = torch.rand(1).item()

        return {
            "coords": dummy_coords,
            "plddt": dummy_plddt,
            "pTM": dummy_ptm,
            "sequence": sequence,
        }

    def save_pdb(self, result: dict, output_path: str):
        """Save predicted structure as a PDB file."""
        coords = result["coords"]
        plddt = result["plddt"]
        sequence = result["sequence"]

        with open(output_path, "w") as f:
            f.write("HEADER    PREDICTED STRUCTURE\n")
            for i, (coord, score) in enumerate(zip(coords, plddt)):
                res_name = sequence[i] if i < len(sequence) else "ALA"
                x, y, z = coord.tolist()
                f.write(
                    f"ATOM  {i+1:5d}  CA  {res_name} A{i+1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{score:6.2f}           C\n"
                )
            f.write("END\n")

    def confidence_analysis(self, result: dict) -> dict:
        """Analyze confidence of predicted structure."""
        plddt = result["plddt"]
        ptm = result["pTM"]

        return {
            "mean_plddt": plddt.mean().item(),
            "high_confidence": (plddt > 90).sum().item(),
            "low_confidence": (plddt < 50).sum().item(),
            "ptm": ptm,
            "overall_confidence": (
                "Very high" if ptm > 0.9
                else "High" if ptm > 0.8
                else "Moderate" if ptm > 0.7
                else "Low"
            ),
        }


# --- Usage ---
pipeline = ProteinStructurePipeline("esmfold")
sequence = pipeline.load_sequence("P04637")  # TP53 (tumor suppressor)
print(f"Loaded TP53 sequence ({len(sequence)} residues)")

# In production: result = pipeline.predict_structure(sequence)
# analysis = pipeline.confidence_analysis(result)
# pipeline.save_pdb(result, "tp53_predicted.pdb")
```

### ESMFold Inference (Real Implementation)

```python
# Actual ESMFold usage:
# import esm
# model = esm.pretrained.esmfold_v1()
# model = model.eval().cuda()
#
# sequence = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
# with torch.no_grad():
#     output = model.infer(sequence)
#
# # output contains:
# # - output["positions"]: (1, L, 3, 3) atom positions
# # - output["plddt"]: (1, L) per-residue confidence
# # - output["ptm"]: (1,) overall confidence
```

## Interview Angle

- **"Explain Levinthal's paradox and what it implies about protein folding."** — With $10^{47}$ possible conformations, random search would take longer than the universe's age. Yet proteins fold in milliseconds. This implies folding follows a directed energy landscape — a "folding funnel" — not random search. The sequence encodes not just the final structure but the folding pathway.

- **"What was the key architectural innovation in AlphaFold2?"** — The Evoformer with dual-track processing (MSA and pair representations) and triangle multiplicative updates that enforce geometric consistency. The MSA track captures evolutionary information (co-evolution → spatial proximity). The pair track captures predicted distances. The triangle updates enforce the constraint that if residue i is close to j and j is close to k, then i should be close to k.

- **"How does AlphaFold3 differ from AlphaFold2?"** — AF3 extends to complexes (protein + DNA/RNA/ligand/ions), replaces the two-track Evoformer with a unified Pairformer, and uses a diffusion module for coordinate generation instead of direct prediction. The diffusion module handles multi-modal outputs (multiple valid binding conformations).

- **"Compare AlphaFold with protein language models like ESM."** — AlphaFold is slower (hours per fold) but more accurate (needs MSA computation). ESM/ESMFold is faster (seconds) and doesn't need MSAs, but less accurate. AlphaFold is better for individual high-quality structures; ESMFold is better for high-throughput screening and applications where speed matters.

- **"What is inverse protein folding?"** — Given a target backbone structure, predict the amino acid sequence that folds into it. ProteinMPNN does this with message passing on residue graphs. It's critical for de novo protein design — RFdiffusion generates backbones, ProteinMPNN designs sequences for those backbones.

- **"How has AlphaFold impacted drug discovery?"** — Before AlphaFold, structure-based drug design required experimental structures (X-ray, cryo-EM, NMR) that took months to years. AlphaFold provides accurate predicted structures in hours, enabling virtual screening against targets that were previously inaccessible. The CDK20 case study is a concrete example: 12 months from target to sub-micromolar inhibitors using only predicted structures.

- **"What are the limitations of current protein structure prediction methods?"** — (1) Multi-domain proteins: AF often predicts domains well but gets relative orientations wrong. (2) Conformational flexibility: AF predicts one static structure, not the ensemble of conformations. (3) Unseen folds: performance degrades on proteins with no homologs. (4) Complexes with many chains: accuracy drops with complex size.

- **"What is RFdiffusion and how does it work?"** — A diffusion model for protein backbone generation. Based on RoseTTAFold, it learns to denoise random 3D coordinates into valid protein backbones. Can be conditioned on desired properties (symmetry, binding pocket shape, size). Combined with ProteinMPNN for sequence design, it enables design of novel proteins not found in nature.

## Common Follow-Up Questions

1. How do you validate that a de novo designed protein actually folds into the predicted structure?
2. What's the significance of the 2024 Nobel Prize in Chemistry for AI for protein science?
3. How do you handle disordered regions or intrinsically disordered proteins?
4. What are the most promising applications of de novo protein design?
5. How do you evaluate whether a predicted structure is reliable enough for drug design?

## Common Mistakes

- **Treating AlphaFold predictions as experimental ground truth.** AF structures have errors (multi-domain orientations, flexible loops, binding pocket side chains). Always validate critical predictions with experimental methods, especially for drug design.
- **Ignoring pLDDT confidence scores.** Low pLDDT regions (< 70) are unreliable. Don't use these regions for binding site analysis or mutation studies. Filter predictions by confidence threshold.
- **Using ESMFold when you need near-experimental accuracy.** ESMFold is fast but trades accuracy for speed. For publication-quality structures or drug design, use AlphaFold2/3 or OpenFold.
- **Assuming one structure per protein is enough.** Many proteins are conformationally dynamic — they exist as ensembles. A single predicted structure can miss important alternative conformations. Use AF-cluster or multiple predictions to capture diversity.
- **Not checking for MSA depth limitations.** AlphaFold quality depends on MSA depth. For proteins with few homologs (orphan sequences, engineered proteins), accuracy drops significantly. Check effective sequence count and use MSA augmentation if needed.

## Connections

- **→ [Scientific ML Foundations](scientific-ml-foundations.md)**: Evoformer and equivariant architectures are built on geometric deep learning principles.
- **→ [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md)**: Predicted structures enable structure-based drug design and virtual screening.
- **→ [Materials Discovery](materials-discovery.md)**: Crystal structure prediction is the materials analog of protein folding.
- **→ [Graph Neural Networks](../architectures/graph-neural-networks.md)**: ProteinMPNN and structure prediction use message passing on residue graphs.
- **→ [Transformers](../architectures/transformers.md)**: Evoformer and ESM are specialized transformer architectures.

## Where to Go Next

- Continue to [Molecular Generation & Drug Discovery](molecular-generation-drug-discovery.md) for drug design applications.
- Explore [Scientific ML Foundations](scientific-ml-foundations.md) for the underlying architectural principles.
- Study [Materials Discovery](materials-discovery.md) for the analogous problem in materials science.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What was the key architectural innovation that made AlphaFold2 a breakthrough over AlphaFold1?", "options": ["Using a deeper transformer with more attention heads", "The Evoformer with dual MSA and pair representations plus triangle multiplicative updates that enforce 3D geometric consistency", "Training on a larger dataset of known protein structures", "Using reinforcement learning to optimize folding simulations"], "correct": 1, "explanation": "AlphaFold2&apos;s Evoformer simultaneously processes MSA (evolutionary) and pair (structural) representations, with triangle multiplicative updates that enforce geometric consistency across residue triplets. This was completely different from AlphaFold1&apos;s distance-prediction-then-optimization approach."}, {"question": "How does AlphaFold3 differ from AlphaFold2 in its approach to coordinate generation?", "options": ["AlphaFold3 predicts distances instead of coordinates", "AlphaFold3 uses a diffusion module that denoises random coordinates into structures, replacing direct coordinate prediction", "AlphaFold3 uses molecular dynamics simulation instead of neural networks", "AlphaFold3 only predicts protein backbone, ignoring side chains"], "correct": 1, "explanation": "AlphaFold3 replaces direct coordinate prediction with a diffusion module. Starting from random noise, it iteratively denoises toward the correct structure. This handles multi-modal outputs better\u2014complexes may have multiple valid binding conformations."}, {"question": "What is Levinthal&apos;s paradox and what does it imply about protein folding?", "options": ["It proves that protein folding is random and unpredictable", "It shows that with 10^47 possible conformations, random search is impossible, so folding must follow a directed pathway or folding funnel", "It demonstrates that proteins fold in microseconds, faster than any simulation can capture", "It proves that sequence alone cannot determine structure"], "correct": 1, "explanation": "Levinthal noted that a 100-residue protein has approximately 10^47 possible conformations, but folds in milliseconds. This implies folding is not random search but follows a directed energy landscape\u2014the folding funnel hypothesis."}, {"question": "What is the advantage of ESMFold over AlphaFold for practical applications?", "options": ["ESMFold is much faster (seconds vs. hours) and does not require MSA computation", "ESMFold is always more accurate than AlphaFold", "ESMFold can predict protein complexes while AlphaFold cannot", "ESMFold requires fewer GPU resources for training"], "correct": 0, "explanation": "ESMFold folds proteins in seconds without computing MSAs, making it suitable for high-throughput applications. However, it trades accuracy for speed\u2014AlphaFold is generally more accurate."}, {"question": "In de novo protein design, what is the role of ProteinMPNN?", "options": ["It predicts the 3D structure from an amino acid sequence", "It takes a target backbone structure and predicts the amino acid sequence that folds into it (inverse folding)", "It screens generated proteins for enzymatic activity", "It computes MSAs for designed sequences"], "correct": 1, "explanation": "ProteinMPNN solves inverse protein folding: given a backbone structure, predict the amino acid sequence. It uses message passing on the residue contact graph. Combined with RFdiffusion (backbone generation), it enables end-to-end de novo protein design."}]'></div>

<div class="flashcard-deck" data-deck-id="protein-structure-prediction" data-cards='[
  {"front": "What was the key architectural innovation that made AlphaFold2 a breakthrough?", "back": "The Evoformer with dual MSA and pair representations plus triangle multiplicative updates that enforce 3D geometric consistency."},
  {"front": "How does AlphaFold3 differ from AlphaFold2?", "back": "AlphaFold3 extends to complexes, uses a unified Pairformer instead of two-track Evoformer, and uses a diffusion module for coordinate generation instead of direct prediction."},
  {"front": "What is Levinthal paradox and what does it imply about protein folding?", "back": "With 10 to the 47 possible conformations, random search is impossible, so folding must follow a directed energy landscape or folding funnel."},
  {"front": "What is inverse protein folding?", "back": "Given a target backbone structure, predict the amino acid sequence that folds into it. ProteinMPNN solves this with message passing on residue contact graphs."},
  {"front": "How has AlphaFold impacted drug discovery?", "back": "Before AlphaFold, structure-based drug design required experimental structures taking months to years. AlphaFold provides accurate predicted structures in hours."},
  {"front": "What are the limitations of current protein structure prediction methods?", "back": "Multi-domain protein orientations can be wrong, conformational flexibility is not captured, performance degrades on proteins with no homologs, and accuracy drops with complex size."},
  {"front": "What is the difference between AlphaFold and ESMFold?", "back": "AlphaFold is slower (hours, needs MSA) but more accurate. ESMFold is faster (seconds, no MSA required) but less accurate, suitable for high-throughput screening."}
]'></div>

## Sources

- Jumper, J. et al. (2021). "Highly accurate protein structure prediction with AlphaFold." *Nature*. — The AlphaFold2 paper (Winner of CASP14).
- Abramson, J. et al. (2024). "Accurate structure prediction of biomolecular interactions with AlphaFold 3." *Nature*. — AlphaFold3 with diffusion module.
- Rives, A. et al. (2021). "Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences." *PNAS*. — ESM protein language model.
- Lin, Z. et al. (2023). "Evolutionary-scale prediction of atomic-level protein structure with a language model." *Science*. — ESMFold.
- Hayes, T. et al. (2024). "Simulating 500 million years of evolution with a language model." *bioRxiv*. — ESM3.
- Watson, J. L. et al. (2023). "De novo design of protein structure and function with RFdiffusion." *Nature*. — RFdiffusion for protein backbone design.
- Dauparas, J. et al. (2022). "Robust deep learning–based protein sequence design using ProteinMPNN." *Science*. — Inverse folding with message passing.
- Levinthal, C. (1969). "How to fold graciously." — The original Levinthal's paradox paper.

