---
title: "YouTube Channels"
tags:
  - resources
  - video-content
  - "difficulty: beginner"
last_reviewed: 2026-07
---
## Channel Tiers

```mermaid
flowchart LR
    ROOT["YouTube Channels"]

    subgraph SG0["Tier 1 - Essential"]
        N0_0["3Blue1Brown"]
        N0_1["Karpathy"]
        N0_2["StatQuest"]
    end

    subgraph SG1["Tier 2 - Deep Learning"]
        N1_0["Yannic Kilcher"]
        N1_1["AI Coffee Break"]
        N1_2["The AI Epiphany"]
    end

    subgraph SG2["Tier 3 - GenAI"]
        N2_0["AI Explained"]
        N2_1["Sam Witteveen"]
        N2_2["AssemblyAI"]
    end

    subgraph SG3["Tier 4 - System Design"]
        N3_0["System Design"]
        N3_1["CodeKarle"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

# YouTube Channels

10+ channels for ML education, ranked by usefulness for interview preparation. Not all channels are equal — some teach concepts well but aren't interview-focused. The notes below tell you what each channel is good for.

**General advice:** YouTube is great for building intuition, but it's passive. Watch with a notebook. Pause and implement things. Use videos to complement your reading and practice, not replace them.

???+ eli5 "🧸 Explain Like I'm 5"
    Not all ML YouTube channels are equally useful for interviews — some are great for building intuition (visual explanations of backpropagation) while others are better for staying current on research (paper walkthroughs). This list is curated and tiered: tier 1 channels are worth your limited study time; lower tiers are optional enrichment. Use the notes to pick channels that fill your specific gaps.

---

## Tier 1: Essential for Interview Prep

### 1. 3Blue1Brown (Grant Sanderson)
**Subscribers:** 8.4M+
**What it covers:** Mathematical foundations of ML — linear algebra, calculus, neural networks, transformers, attention.
**Why it's essential:** The best visual explanations of math anywhere. Grant's neural network series builds intuition for backpropagation that no textbook matches. The linear algebra series is the fastest way to refresh your LA knowledge.
**Best for:** Building deep intuition. Watch before you read the textbook, not after.
**Key playlists:** "Neural Networks" (4 videos), "Essence of Linear Algebra" (16 videos), "Essence of Calculus" (12 videos)
**Interview relevance:** Very high — the intuition you build here shows up in "explain X" questions.

### 2. Andrej Karpathy
**Subscribers:** 1.53M
**What it covers:** Neural networks from scratch, LLM internals, practical deep learning.
**Why it's essential:** Former Tesla AI Director and OpenAI researcher. His "Neural Networks: Zero to Hero" series builds a GPT from scratch in code. No hand-waving, no magic — you see every matrix multiplication.
**Best for:** Understanding how things actually work, not just how to use them.
**Key videos:** "Let's build GPT from scratch" (2 hours), "The spelled-out intro to language modeling" (1 hour), "Neural Networks: Zero to Hero" playlist
**Interview relevance:** Very high — if you can explain what Andrej teaches, you can answer most deep learning questions.

### 3. StatQuest with Josh Starmer
**Subscribers:** 1.65M
**What it covers:** Statistics, ML algorithms, and math — explained with simple analogies and visualizations.
**Why it's essential:** Breaks down complex topics into digestible pieces. His "StatQuest" format builds from simple to complex. Covers both the "what" and the "why" without overwhelming math.
**Best for:** Quick understanding of an algorithm before you dive into the details. Also good for last-minute review.
**Key playlists:** "Machine Learning" playlist, "Statistics Fundamentals" playlist, individual videos on specific algorithms (Random Forest, XGBoost, etc.)
**Interview relevance:** High — his explanations are exactly the kind of clear, structured answers interviewers want.

---

## Tier 2: Highly Recommended

### 4. Two Minute Papers (Károly Zsolnai-Fehér)
**Subscribers:** 1.82M
**What it covers:** Latest ML research papers explained in short, accessible videos.
**Why it's useful:** Great for staying current with ML research without reading every paper. Good for "what's new in ML" small talk in interviews.
**Best for:** Broad awareness of recent advances. Don't use this as your primary study resource.
**Key videos:** Watch whatever is recent — the channel covers the most impactful new papers.
**Interview relevance:** Medium — good for staying current, not for deep understanding.

### 5. Yannic Kilcher
**Subscribers:** 325K
**What it covers:** In-depth explanations of ML research papers, especially Transformers, LLMs, and cutting-edge research.
**Why it's useful:** Goes deeper than Two Minute Papers. Paper explanations with actual math and code. Good for understanding papers you can't read yourself.
**Best for:** Understanding specific papers you've been assigned or that are relevant to your target role.
**Key videos:** His Transformer explanations, GPT series, and papers on attention mechanisms.
**Interview relevance:** Medium-High — good for research-oriented roles.

### 6. Lex Fridman
**Subscribers:** 5M
**What it covers:** Long-form interviews with ML researchers, engineers, and scientists.
**Why it's useful:** Gives you the big picture — where the field is going, what problems matter, how top researchers think. Good for developing your own perspective on ML.
**Best for:** Background listening during commutes or exercise. Don't use this for focused study.
**Key episodes:** Interviews with Andrej Karpathy, Ilya Sutskever, Yann LeCun, Geoffrey Hinton, Demis Hassabis.
**Interview relevance:** Medium — helps you think about ML at a higher level, which shows in behavioral interviews and discussions.

### 7. The AI Epiphany
**Subscribers:** 200K+
**What it covers:** Deep dives into ML papers, algorithms, and concepts with clear visualizations.
**Why it's useful:** Fills the gap between "too simple" and "too academic." Good visual explanations of modern architectures and techniques.
**Best for:** Understanding specific modern techniques (LoRA, RLHF, chain-of-thought, etc.)
**Key videos:** Transformer internals, RLHF explanation, LoRA explanation.
**Interview relevance:** High — covers exactly the modern techniques that come up in interviews.

---

## Tier 3: Supplementary

### 8. Fast.ai (Jeremy Howard)
**Subscribers:** 200K+
**What it covers:** Practical deep learning — top-down approach, starting with working code, then understanding theory.
**Why it's useful:** Jeremy Howard's teaching style is unique — he gets you building working models fast, then fills in the theory. The fast.ai library abstracts away boilerplate.
**Best for:** Learning by doing. If you struggle with purely theoretical courses, try this.
**Key playlists:** "Practical Deep Learning for Coders" (free course), "From Deep Learning Foundations to Stable Diffusion."
**Interview relevance:** Medium-High — practical skills, but may not prepare you for theory-heavy interviews.

### 9. Machine Learning Street Talk
**Subscribers:** 217K
**What it covers:** In-depth discussions with ML researchers about fundamental concepts, philosophy of AI, and cutting-edge research.
**Why it's useful:** Deep intellectual engagement with ML ideas. Good for developing nuanced views on topics like consciousness, intelligence, and the limits of current approaches.
**Best for:** Advanced practitioners who want to think deeply about ML. Not for beginners.
**Key episodes:** Discussions with Yoshua Bengio, Marcus Hutter, Murray Shanahan.
**Interview relevance:** Medium — helps with research-oriented discussions and "what do you think about X" questions.

### 10. DeepLearning.AI (Andrew Ng)
**Subscribers:** 680K
**What it covers:** ML concepts, career advice, and special topic series (Generative AI, MLOps, etc.)
**Why it's useful:** Andrew Ng is one of the best ML educators. The short "DLAI" videos are good for quick concept refreshers. The longer courses (available on Coursera, summarized on YouTube) are structured learning paths.
**Best for:** Quick concept review and career advice. The YouTube content is more supplementary than the full Coursera courses.
**Key playlists:** "AI for Everyone" (high-level), "Machine Learning Specialization" (fundamentals), "Generative AI for Everyone."
**Interview relevance:** Medium-High — especially for fundamentals and career advice.

### 11. Sentdex (Harrison Kinsley)
**Subscribers:** 1.44M
**What it covers:** Python programming, ML implementations, robotics, and game AI.
**Why it's useful:** Practical coding tutorials. Good for seeing ML implemented in Python from scratch. Less academic, more hands-on.
**Best for:** Building things. If you learn by coding along, this is a good channel.
**Key playlists:** "Machine Learning with Python" playlist, "Neural Networks from Scratch."
**Interview relevance:** Medium — good for coding skills, less for theory.

### 12. Aladdin Persson
**Subscribers:** 92K
**What it covers:** Paper implementations in PyTorch — GANs, Transformers, Diffusion models, and more.
**Why it's useful:** Clean, well-explained implementations of important architectures. If you want to understand an architecture, watching someone implement it is invaluable.
**Best for:** Understanding architectures through implementation. Good companion to reading papers.
**Key videos:** Transformer from scratch, GAN implementations, Diffusion model implementations.
**Interview relevance:** Medium-High — implementation understanding helps in coding interviews and architecture discussions.

---

## How to Use YouTube for Interview Prep

**Don't just watch passively.** The most effective approach:

1. **Before reading a paper or chapter:** Watch the relevant video to build intuition. This makes the technical reading much faster.

2. **While watching:** Take notes. Pause and think about what you'd say if asked to explain this in an interview.

3. **After watching:** Try to explain the concept out loud without notes. If you can't, rewatch the relevant section.

4. **For review:** Use StatQuest or 3Blue1Brown videos for quick refreshers the day before an interview.

**Time management:** YouTube is a time sink if you're not careful. Set a timer. Watch one or two videos per topic, then move to active practice. The goal is understanding, not completion.

**Skip the commentary videos.** "AI will change everything" and "Is AGI coming?" videos are entertaining but don't help you pass interviews. Focus on educational content.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is 3Blue1Brown considered essential for ML interview preparation?", "options": ["It covers the most ML papers", "Grant Sanderson provides the best visual explanations of mathematical foundations (linear algebra, calculus, neural networks) that build deep intuition showing up in explain-X interview questions", "It is the most subscribed ML channel", "It provides coding tutorials"], "correct": 1, "explanation": "3Blue1Brown builds mathematical intuition through exceptional visualizations. The neural network series creates understanding of backpropagation that no textbook matches, and the linear algebra series is the fastest way to refresh LA knowledge. This intuition directly translates to clear explanations in interviews."}, {"question": "What makes Andrej Karpathy&#39;s content uniquely valuable for ML interview prep?", "options": ["He covers the broadest range of topics", "As former Tesla AI Director and OpenAI researcher, his &#39;Neural Networks: Zero to Hero&#39; series builds a GPT from scratch showing every matrix multiplication, providing implementation-level understanding of how things actually work", "His videos are the shortest available", "He only covers theoretical topics"], "correct": 1, "explanation": "Karpathy&#39;s teaching style eliminates hand-waving. Building GPT from scratch, implementing backpropagation, and training language models from first principles provides the deep understanding needed to answer any deep learning question confidently. If you can explain what Andrej teaches, you can answer most DL questions."}, {"question": "How should YouTube be used effectively for interview prep without becoming a time sink?", "options": ["Watch as many videos as possible in the weeks before interviews", "Watch one or two videos per topic to build intuition, then move to active practice; use videos to complement reading and practice, not replace them; set a timer to avoid passive consumption", "Only watch YouTube and skip all other preparation", "Watch videos at 2x speed to cover more content"], "correct": 1, "explanation": "YouTube is great for building intuition but is passive learning. The effective approach is: watch before reading to build intuition, take notes while watching, try to explain concepts aloud without notes after watching, and use StatQuest or 3Blue1Brown for quick refreshers before interviews. Limit time to prevent it replacing active practice."}, {"question": "What tier of YouTube channels is most important for direct interview preparation?", "options": ["Tier 3 supplementary channels", "Tier 1 (3Blue1Brown, Andrej Karpathy, StatQuest) because they build the mathematical intuition, implementation understanding, and clear explanations that directly show up in interview responses", "All tiers are equally important", "YouTube should not be used for interview prep"], "correct": 1, "explanation": "Tier 1 channels provide the highest return on time investment. 3Blue1Brown builds mathematical intuition, Karpathy provides implementation-level understanding, and StatQuest gives clear structured explanations of algorithms. These directly map to what interviewers ask: explain X, derive Y, implement Z."}, {"question": "What type of YouTube content should be avoided during interview preparation?", "options": ["All educational content", "Commentary and opinion videos (AI will change everything, Is AGI coming?) that are entertaining but do not help pass interviews; focus on educational content with concrete learning outcomes", "Short videos under 10 minutes", "Videos from non-English channels"], "correct": 1, "explanation": "AI commentary, speculation about AGI, and hot-take videos are entertaining but provide zero preparation value for interviews. Interviewers test specific technical knowledge and problem-solving ability, not opinions about the future of AI. Focus time on educational content with concrete learning outcomes."}]'></div>

<div class="flashcard-deck" data-deck-id="youtube-channels" data-cards='[{"front": "Why is 3Blue1Brown considered essential for ML interview prep?", "back": "Grant Sanderson provides exceptional visual explanations of mathematical foundations (linear algebra, calculus, neural networks) that build deep intuition for explain-X questions."}, {"front": "What makes Andrej Karpathy content uniquely valuable for ML prep?", "back": "His Neural Networks: Zero to Hero series builds a GPT from scratch showing every matrix multiplication, providing implementation-level understanding."}, {"front": "How should YouTube be used effectively for interview prep?", "back": "Watch before reading to build intuition, take notes, try to explain concepts aloud without notes afterward. Set a timer to avoid passive consumption."}, {"front": "What tier of YouTube channels is most important for interview prep?", "back": "Tier 1: 3Blue1Brown (intuition), Andrej Karpathy (implementation), StatQuest (clear structured explanations). These map directly to interview questions."}, {"front": "What type of YouTube content should be avoided?", "back": "Commentary and opinion videos (AI will change everything, Is AGI coming?) - entertaining but zero preparation value. Focus on educational content."}, {"front": "What is the learning outcome from StatQuest videos?", "back": "Clear, structured explanations of individual ML algorithms with memorable visuals - excellent for rapid refreshers before interviews."}]'></div>
