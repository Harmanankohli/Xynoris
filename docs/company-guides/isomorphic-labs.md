---
title: Isomorphic Labs Interview Guide
tags:
  - company-guides
  - isomorphic-labs
  - drug-discovery
  - protein-modeling
  - alphafold
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Isomorphic Labs Interview Guide

Isomorphic Labs is a DeepMind spin-off focused on AI-driven drug discovery. Founded by Demis Hassabis, the company leverages DeepMind's breakthroughs in protein structure prediction (AlphaFold) to revolutionize the drug discovery pipeline. The interview process reflects the company's unique position at the intersection of ML research and pharmaceutical development — you need both deep ML expertise and enough biology knowledge to have informed conversations with domain scientists.

???+ eli5 "🧸 Explain Like I'm 5"
    Drug discovery normally takes 10–15 years and billions of dollars to find a molecule that cures a disease. Isomorphic uses AlphaFold (which predicts the 3D shape of proteins) to speed that process up by letting computers test millions of molecules virtually before any lab work begins. Their interviews expect you to understand both the ML (graph neural networks, geometric deep learning) and the biology (protein structure, binding pockets) — two fields most engineers know separately, rarely together.

```mermaid
flowchart LR
  A[Application] --> B[Recruiter Screen]
  B --> C[Technical Phone]
  C --> D[Research Presentation]
  D --> E[Onsite]
  E --> F[Final Round]
  F --> G[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Recruiter Screen | Video | 30 min | Background, motivation, domain fit (ML + biology interest) |
    | Technical Phone Screen | Video + editor | 60 min | ML fundamentals + scientific ML problem |
    | Research Presentation | Video | 30–45 min | Present your research (ML, computational biology, or both) |
    | Onsite (Virtual) | 4–5 interviews | 45–60 min each | Coding, ML depth, biology/chemistry, system design, culture |
    | Final Round | Video | 45 min | Executive / team fit with leadership |
    
    The process is rigorous but focused. Unlike FAANG, Isomorphic isn't testing generic algorithmic ability — they want to see if you can apply ML to scientific problems. The biology knowledge bar is higher than at DeepMind proper, because Isomorphic's mission is entirely drug discovery.
    
    ### Technical Phone Screen
    
    A 60-minute interview combining ML fundamentals with a scientific ML problem. The ML portion covers core concepts (transformers, attention, training dynamics) but with a scientific slant — expect questions about graph neural networks for molecular representation, equivariance in protein modeling, or uncertainty in biological predictions.
    
    The problem-solving portion may involve implementing a simplified molecular property predictor or working through a protein featurization scheme. Python is expected; familiarity with PyTorch Geometric or RDKit is a strong plus.

=== "Onsite Technical"
    ## Company Snapshot
    
    | Aspect | Detail |
    |--------|--------|
    | **Founded** | 2021 (spin-off from DeepMind) |
    | **Focus** | AI-driven drug discovery, protein modeling, molecular generation |
    | **Key Technology** | AlphaFold, diffusion models for molecular design, ML-driven screening |
    | **Size** | ~200–300 employees (mostly research scientists and engineers) |
    | **Funding** | Alphabet-backed; operates independently |
    | **Culture** | Research-heavy, interdisciplinary, biology-meets-ML |
    | **Locations** | London (HQ), Lausanne |
    
    ### Research Presentation
    
    You present your research for 20–25 minutes, followed by 15–20 minutes of questions. The audience includes ML researchers and computational biologists. They will probe:
    
    - **ML depth**: Why did you choose this architecture? What are its limitations? How would you improve it?
    - **Scientific validity**: Are your evaluation metrics appropriate? How does your method compare to domain-specific baselines?
    - **Biology relevance**: How would your method apply to real biological problems? What are the assumptions your method makes about biological data?
    
    If you don't have biology-related research, show strong connections: "My work on graph neural networks for social networks can be directly applied to molecular graph prediction because..."
    
    ### Coding Round
    
    Isomorphic's coding interview tests algorithmic problem-solving with a scientific flavor. Expect problems involving:
    
    - **Molecular operations**: Manipulating SMILES strings, computing molecular properties from first principles.
    - **Graph algorithms**: Graph traversal for molecular structures, finding substructures (scaffolds).
    - **Numerical methods**: Implementing optimization algorithms that appear in molecular modeling (conjugate gradient for energy minimization, sampling algorithms).
    - **Data structures**: Efficient storage and retrieval of molecular databases (fingerprint-based lookup).
    
    The bar is similar to DeepMind's — hard LeetCode problems with mathematical/algorithmic depth. Python is standard.
    
    ### ML Depth Round
    
    This round tests deep understanding of ML methods critical to drug discovery:
    
    - **Graph neural networks**: Message passing, equivariance (E(n) equivariant GNNs), graph transformers. Be able to explain why equivariance matters for molecular modeling.
    - **Diffusion / flow matching**: Generative molecular design. How does latent diffusion work for molecules? What's the advantage of flow matching for molecular generation?
    - **Uncertainty quantification**: Biological data is noisy and sparse. How do you design models that know what they don't know? Expected calibration error, conformal prediction, ensemble methods.
    - **Active learning**: How do you select which experiments to run next? Acquisition functions, batch selection, exploration vs exploitation in molecular space.
    - **AlphaFold internals**: Understand the architecture (Evoformer, structure module, recycling). What are AlphaFold's limitations? How would you extend it?
    
    ### Biology/Chemistry Knowledge Round
    
    This is the round that distinguishes Isomorphic from typical ML interviews. You do not need a PhD in biology, but you must demonstrate:
    
    - **Protein basics**: Amino acids, protein folding, sequence-structure-function relationship.
    - **Molecular basics**: Small molecules vs biologics, binding affinity, ADME properties, drug-likeness (Lipinski's Rule of Five).
    - **Key concepts**: What is a ligand? What is a target? What does "docking" mean? What is a molecular dynamics simulation?
    - **Assay types**: Binding assays (IC50, Ki), functional assays (EC50), phenotypic assays.
    
    The interviewer is not testing your biology knowledge per se — they are testing whether you can have productive conversations with domain scientists. Showing curiosity and the ability to quickly learn biological concepts is valued more than memorized facts.
    
    ## Preparation Checklist
    
    - [ ] Study AlphaFold paper (Jumper et al., Nature 2021) — understand Evoformer, structure module, recycling, and limitations
    - [ ] Read recent Isomorphic Labs blog posts and publications
    - [ ] Study GNN architectures: message passing neural networks, equivariant networks (EGNN, SE(3)-Transformers), graph transformers
    - [ ] Study diffusion models and flow matching for molecular generation
    - [ ] Learn basic protein chemistry: amino acids, folding, structure prediction, binding
    - [ ] Learn basic drug discovery concepts: targets, ligands, assays, ADME, Lipinski's Rule of Five
    - [ ] Get hands-on with RDKit, PyTorch Geometric, or OpenFold
    - [ ] Practice explaining ML concepts to non-experts
    - [ ] Prepare a research presentation that connects your work to drug discovery
    - [ ] Study active learning and Bayesian optimization for experimental design
    
    ## Resources
    
    - [AlphaFold Paper (Jumper et al., 2021)](https://www.nature.com/articles/s41586-021-03819-2)
    - [AlphaFold Blog Post (DeepMind)](https://deepmind.google/discover/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/)
    - [Isomorphic Labs Website](https://www.isomorphiclabs.com/)
    - [E(n) Equivariant Normalizing Flows (Satorras et al., 2021)](https://arxiv.org/abs/2102.09844)
    - [Equiformer (Liao et al., 2023)](https://arxiv.org/abs/2302.07800)
    - [GeoDiff: A Geometric Diffusion Model for Molecular Conformation Generation (Xu et al., 2022)](https://arxiv.org/abs/2203.02923)
    - [RDKit Documentation](https://www.rdkit.org/docs/)
    - [Drug Discovery ML Guide (Schneider, 2018)](https://www.nature.com/articles/s41586-018-0636-7)
    
    ## Sources
    
    - [AI for Science: Structure Prediction](../deep-learning/ai-for-science/protein-structure-prediction.md)
    - [AI for Science: Molecular Modeling](../deep-learning/ai-for-science/scientific-ml-foundations.md)
    - [Scientific ML Platform Design](../ml-system-design/genai-case-studies/scientific-ml-platform.md)
    - [DeepMind Interview Guide](deepmind.md)
    - AlphaFold: Jumper et al., Nature 2021

=== "System Design"
    ### System Design Round
    
    Design a system for drug discovery ML:
    
    - **Molecular data pipeline**: Ingesting, standardizing, and featurizing millions of compounds from diverse sources (ChEMBL, PubChem, internal assays). Handling missing data, assay normalization.
    - **Training infrastructure**: Distributed training for large GNNs. Experiment tracking for scientific reproducibility. Model registry for regulated workflows.
    - **Active learning loop**: Design the closed loop between ML predictions and wet lab experiments. How do you handle the 1–2 week feedback cycle?
    - **Evaluation pipeline**: How do you validate that your model's predictions hold up in the wet lab? Retrospective validation, prospective validation, experimental design.

=== "Behavioral"
    ### Culture Round
    
    Isomorphic's culture is deeply interdisciplinary. You'll discuss:
    
    - Why you're interested in AI for drug discovery.
    - How you approach collaborating with non-ML experts (chemists, biologists).
    - Your views on reproducibility and scientific rigor in ML.
    - How you think about the societal impact of AI-driven drug discovery.
    
    Isomorphic values intellectual curiosity, scientific rigor, and a genuine desire to apply ML to problems that matter. Candidates who view biology as "just another domain to apply ML to" are less competitive than those who are genuinely interested in the scientific challenges.
    
    ## What They Value
    
    - **AlphaFold expertise**: Understanding AlphaFold's architecture and limitations is almost expected. Even if you didn't work on it, being able to discuss it in depth is a strong signal.
    - **Scientific ML rigor**: Not just building models that work, but understanding why they work, when they fail, and how to evaluate them properly in a scientific context.
    - **Interdisciplinary communication**: Can you explain a GNN to a biologist and a protein concept to an ML engineer? This is tested in every round.
    - **Uncertainty awareness**: Biological data is noisy, sparse, and expensive. Models that are confidently wrong are worse than models that say "I don't know." This mindset should permeate your answers.
    - **Reproducibility**: Drug discovery is regulated. Your ML workflows must be auditable, reproducible, and versioned.
    
    ## Frequently Asked Questions
    
    **Do I need a biology background?**
    Not necessarily, but you need to demonstrate genuine interest and foundational knowledge. Study amino acids, protein structure basics, molecular properties (logP, molecular weight), and key drug discovery concepts. Showing that you've done the pre-work is essential.
    
    **How does this compare to DeepMind interviews?**
    Similar rigor, but with a stronger emphasis on domain-specific ML (GNNs, equivariance, molecular generation). The coding bar is similar to DeepMind's. The biology knowledge requirement is unique to Isomorphic.
    
    **What is the work culture like?**
    More applied than DeepMind — you're building systems that directly impact drug discovery pipelines. There is less emphasis on publishing papers and more on making predictions that work in the wet lab. That said, Isomorphic still publishes research and maintains a strong academic orientation.
    
    **Is this a research or engineering role?**
    Both. Isomorphic hires Research Scientists (drive the ML methodology) and Research Engineers (build the infrastructure). Engineering roles still require strong ML fundamentals; research roles still require strong engineering skills.
    
    ## Connections
    
    - **[AI for Science: Structure Prediction](../deep-learning/ai-for-science/protein-structure-prediction.md)** — AlphaFold architecture, protein structure prediction
    - **[AI for Science: Molecular Modeling](../deep-learning/ai-for-science/scientific-ml-foundations.md)** — GNNs, molecular featurization, property prediction
    - **[AI for Science: Generative Design](../deep-learning/ai-for-science/molecular-generation-drug-discovery.md)** — molecular generation, latent diffusion for molecules
    - **[Scientific ML Platform Design](../ml-system-design/genai-case-studies/scientific-ml-platform.md)** — drug discovery platform system design
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What makes AlphaFold&#39;s architecture unique compared to standard protein structure prediction methods?", "options": ["It uses a simple CNN without attention", "Its Evoformer architecture uses pair-wise representations and attention over multiple sequence alignments, enabling it to capture evolutionary and physical constraints simultaneously", "It relies entirely on molecular dynamics simulations", "It predicts protein sequences rather than structures"], "correct": 1, "explanation": "AlphaFold&#39;s Evoformer maintains both a sequence-level representation and a pair-wise residue-residue representation, with attention operating over the multiple sequence alignment to capture evolutionary information. The structure module then converts these representations into 3D coordinates using iterative refinement."}, {"question": "Why is equivariance important for graph neural networks in molecular modeling?", "options": ["It makes training faster", "Molecular properties should be invariant or equivariant to rotations and translations — a molecule&#39;s energy doesn&#39;t change if you rotate it, but its 3D coordinates do. Equivariant networks respect these symmetries", "It reduces memory usage", "It eliminates the need for training data"], "correct": 1, "explanation": "Physical systems have symmetries: rotating a molecule doesn&#39;t change its energy (invariance) but does change the coordinate representation (equivariance). Standard GNNs are not rotationally equivariant, meaning they need to learn these symmetries from data. Equivariant GNNs (EGNN, SE(3)-Transformers) build these symmetries into the architecture, improving sample efficiency and generalization."}, {"question": "What is the role of active learning in Isomorphic Labs&#39; drug discovery pipeline?", "options": ["It replaces the need for wet lab experiments entirely", "It selects which molecules to synthesize and test next, maximizing information gain per experiment given the high cost and low throughput of wet lab validation", "It automates the synthesis process", "It filters out toxic compounds"], "correct": 1, "explanation": "Wet lab experiments are expensive and low-throughput (~100 compounds/week). Active learning selects the most informative molecules to test next — those that maximize model improvement (exploration) while finding active compounds (exploitation). This is critical for drug discovery where each experiment costs hundreds to thousands of dollars."}, {"question": "What background does Isomorphic Labs expect from a Research Scientist candidate regarding biology?", "options": ["A PhD in molecular biology", "Deep ML expertise plus foundational biology knowledge (proteins, molecules, assays) and genuine interest in learning more — they test whether you can have productive conversations with domain scientists", "No biology knowledge needed", "Completion of an online biology course"], "correct": 1, "explanation": "Isomorphic Labs values interdisciplinary communication. You don&#39;t need a biology PhD, but you must demonstrate foundational knowledge (amino acids, protein structure, binding affinity, ADME) and the ability to learn domain concepts quickly. The biology round tests whether you can have productive scientific conversations with biologists and chemists."}, {"question": "How does the Isomorphic Labs interview process differ from DeepMind&#39;s?", "options": ["It is identical to DeepMind&#39;s", "Same rigor, but with stronger emphasis on domain-specific ML (GNNs, equivariance, molecular generation) and includes a biology/chemistry knowledge round unique to drug discovery", "It is easier than DeepMind&#39;s", "It focuses only on biology knowledge and skips ML depth"], "correct": 1, "explanation": "Both require deep ML expertise and strong coding. Isomorphic adds domain-specific expectations: molecular GNNs, equivariance, active learning, uncertainty quantification, and a biology knowledge round. The focus is more applied — building systems that make testable predictions for drug discovery."}]' />

