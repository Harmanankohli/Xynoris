---
title: "Account Integrity: Fake Accounts, Bots, and Coordinated Behavior"
tags:
  - ml-system-design
  - trust-safety
  - account-integrity
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Account Integrity: Fake Accounts, Bots, and Coordinated Behavior

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Fraud Detection](fraud-detection-deep-dive.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Account integrity catches fake accounts before they can spam, manipulate votes, or spread misinformation. A bot farm that creates 10,000 accounts will show patterns a human wouldn't — same device, same IP range, accounts created in bursts at 3 AM, all following the same accounts seconds after creation. The ML system spots these behavioral fingerprints at registration time and during ongoing activity, like a bouncer who checks whether the person at the door matches the ID they're showing.

## Problem Statement

Design a system to detect fake accounts, automated bots, coordinated inauthentic behavior, and account takeover across a platform with billions of accounts. The system must operate at registration time, during ongoing activity, and through retrospective sweeps.

---

## Requirements

### Functional

| Requirement | Description |
|---|---|
| Registration-time detection | Flag suspicious accounts at creation |
| Ongoing behavior monitoring | Detect compromised or pivoted accounts |
| Coordinated behavior detection | Identify organized campaigns and rings |
| Account takeover detection | Detect credential stuffing and session hijacking |
| Triage and action | Route to enforcement (suspend, limit, challenge) |

### Non-Functional

| Requirement | Target |
|---|---|
| Registration scoring | <500ms (inline with signup flow) |
| Behavioral scoring | <1s (near-real-time) |
| Coordinated detection | Batch (hourly/daily sweeps) |
| Scale | Billions of accounts, millions of new registrations/day |
| False positive rate | <0.1% on legitimate users |

---

## Threat Model

```mermaid
graph TB
    subgraph "Account Lifecycle Threats"
        REG[Registration] -->|Fake accounts| ACTIVE[Active Use]
        REG -->|Bot registration| ACTIVE
        ACTIVE -->|Account takeover| COMPROMISED[Compromised]
        ACTIVE -->|Coordinated behavior| CAMPAIGN[Campaign]
        ACTIVE -->|Spam/abuse| ENFORCE[Enforcement]
    end

    subgraph "Attack Vectors"
        CREDENTIAL[Credential Stuffing]
        PHISHING[Phishing]
        SOCIAL[Social Engineering]
        SYNTHETIC[Synthetic Identity]
        FARMS[Click Farms]
    end

    CREDENTIAL --> COMPROMISED
    PHISHING --> COMPROMISED
    SOCIAL --> COMPROMISED
    SYNTHETIC --> REG
    FARMS --> REG

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## High-Level Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        REG_EVENT[Registration Event]
        LOGIN_EVENT[Login Event]
        ACTION_EVENT[User Action]
        CONTENT_EVENT[Content Creation]
        DEVICE[Device Signals]
    end

    subgraph "Detection Layers"
        subgraph "Layer 1: Registration"
            REG_RULES[Rule Engine]
            REG_ML[Registration ML Model]
            REG_GRAPH[Graph Signals]
        end

        subgraph "Layer 2: Behavioral"
            BEHAVIOR_ML[Behavior Model]
            ANOMALY[Anomaly Detection]
            SEQUENCE[Sequence Model]
        end

        subgraph "Layer 3: Coordinated"
            COMMUNITY[Community Detection]
            TEMPORAL[Temporal Clustering]
            CONTENT_SIM[Content Similarity]
        end

        subgraph "Layer 4: Account Takeover"
            CREDENTIAL[Credential Check]
            SESSION[Session Analysis]
            DEVICE_SHIFT[Device Change Detection]
        end
    end

    subgraph "Decision Engine"
        AGGREGATE[Signal Aggregator]
        RISK_SCORE[Risk Score]
        ACTION_ENGINE[Action Engine]
    end

    subgraph "Actions"
        ALLOW[Allow]
        CHALLENGE[Challenge - CAPTCHA/2FA]
        LIMIT[Limited Functionality]
        SUSPEND[Suspend]
        REVIEW[Manual Review]
    end

    REG_EVENT --> REG_RULES
    REG_EVENT --> REG_ML
    REG_EVENT --> REG_GRAPH
    LOGIN_EVENT --> CREDENTIAL
    LOGIN_EVENT --> SESSION
    LOGIN_EVENT --> DEVICE_SHIFT
    ACTION_EVENT --> BEHAVIOR_ML
    ACTION_EVENT --> ANOMALY
    CONTENT_EVENT --> CONTENT_SIM
    ACTION_EVENT --> COMMUNITY
    ACTION_EVENT --> TEMPORAL

    REG_RULES --> AGGREGATE
    REG_ML --> AGGREGATE
    REG_GRAPH --> AGGREGATE
    BEHAVIOR_ML --> AGGREGATE
    ANOMALY --> AGGREGATE
    SEQUENCE --> AGGREGATE
    COMMUNITY --> AGGREGATE
    TEMPORAL --> AGGREGATE
    CONTENT_SIM --> AGGREGATE
    CREDENTIAL --> AGGREGATE
    SESSION --> AGGREGATE
    DEVICE_SHIFT --> AGGREGATE

    AGGREGATE --> RISK_SCORE
    RISK_SCORE --> ACTION_ENGINE
    ACTION_ENGINE --> ALLOW
    ACTION_ENGINE --> CHALLENGE
    ACTION_ENGINE --> LIMIT
    ACTION_ENGINE --> SUSPEND
    ACTION_ENGINE --> REVIEW

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Bot Detection

### Behavioral Signals

| Signal Category | Features | Bot Indicator |
|---|---|---|
| Timing | Inter-event intervals, session duration | Too regular, no variance |
| Navigation | Click patterns, scroll behavior | Linear, no backtracking |
| Input | Typing speed, mouse movement | Noisy or perfectly smooth |
| Content | Post frequency, reply patterns | Templated, repetitive |
| Session | Session length, time between sessions | Suspiciously consistent |

### CAPTCHA Integration

```mermaid
graph LR
    RISK[Registration Risk Score] --> LOW{Low Risk}
    RISK --> MED{Medium Risk}
    RISK --> HIGH{High Risk}

    LOW -->|Score < 0.3| NOCAPTCHA[No CAPTCHA]
    MED -->|0.3 - 0.7| INVISIBLE[Invisible CAPTCHA]
    HIGH -->|Score > 0.7| VISIBLE[Visible CAPTCHA]

    NOCAPTCHA --> ALLOW[Allow Registration]
    INVISIBLE --> PASS{Pass?}
    VISIBLE --> PASS2{Pass?}

    PASS -->|Yes| ALLOW
    PASS -->|No| BLOCK[Block]
    PASS2 -->|Yes| ALLOW
    PASS2 -->|No| BLOCK

linkStyle default stroke:#888,stroke-width:1.5px;
```

### ML Model for Bot Detection

| Model Component | Input | Architecture |
|---|---|---|
| Behavioral encoder | Mouse/keyboard/touch events | LSTM or Transformer |
| Content encoder | Text, images posted | BERT / CNN |
| Metadata encoder | Device, IP, timing features | XGBoost |
| Fusion layer | Concatenated embeddings | MLP |
| Output | Bot probability | Sigmoid |

---

## Fake Account Detection

### Registration Signals

| Signal | Description | Weight |
|---|---|---|
| Email domain | Disposable email, free vs. corporate | Medium |
| Phone number | VoIP, prepaid, country mismatch | Medium |
| IP address | VPN, proxy, datacenter, residential | High |
| Device fingerprint | Emulator, headless browser, spoofed | High |
| Registration velocity | Accounts from same device/IP | High |
| Form interaction | Autofill, copy-paste, timing | Medium |
| Name quality | Random strings, common patterns | Low |

### Network Analysis for Fake Accounts

```mermaid
graph TB
    subgraph "Account Graph"
        A1[Account 1] --> D1[Device A]
        A2[Account 2] --> D1
        A3[Account 3] --> D1
        A4[Account 4] --> D2[Device B]
        A5[Account 5] --> D2
        A1 --> IP1[IP Pool X]
        A2 --> IP1
        A3 --> IP2[IP Pool Y]
        A4 --> IP1
        A5 --> IP2
    end

    subgraph "Detection"
        CLUSTER[Community Detection]
        DENSITY[Edge Density Analysis]
        ANOMALY_GRAPH[Structural Anomaly]
    end

    D1 --> CLUSTER
    D2 --> CLUSTER
    IP1 --> DENSITY
    IP2 --> DENSITY

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Content Analysis

| Technique | What It Detects |
|---|---|
| Duplicate content detection | Accounts posting identical content |
| Template detection | Slight variations of same message |
| Language model perplexity | Bot-generated vs. human text |
| Profile completeness | Empty bios, default avatars |
| Activity patterns | Burst activity then silence |

---

## Coordinated Inauthentic Behavior

### Detection Strategies

| Strategy | Description | Signals |
|---|---|---|
| Temporal clustering | Actions happening in synchronized bursts | Timestamp correlation |
| Content similarity | Near-duplicate posts across accounts | Jaccard similarity, embedding distance |
| Network clustering | Accounts interacting primarily with each other | Graph community detection |
| Narrative alignment | Pushing same narrative/hashtag | Topic modeling, stance detection |
| Behavioral mirroring | Identical action sequences | Sequence alignment |

### Coordinated Campaign Detection Pipeline

```mermaid
graph TB
    subgraph "Feature Extraction"
        TEMPORAL_F[Temporal Features]
        CONTENT_F[Content Features]
        NETWORK_F[Network Features]
        BEHAVIOR_F[Behavioral Features]
    end

    subgraph "Clustering"
        TEMPORAL_C[Temporal Clustering]
        CONTENT_C[Content Clustering]
        NETWORK_C[Network Community Detection]
    end

    subgraph "Cross-Signal Fusion"
        OVERLAP[Cluster Overlap Analysis]
        SCORE[Campaign Confidence Score]
    end

    subgraph "Investigation"
        REVIEW[Human Review]
        ATTRIBUTION[Attribution Analysis]
        ENFORCEMENT[Network Enforcement]
    end

    TEMPORAL_F --> TEMPORAL_C
    CONTENT_F --> CONTENT_C
    NETWORK_F --> NETWORK_C

    TEMPORAL_C --> OVERLAP
    CONTENT_C --> OVERLAP
    NETWORK_C --> OVERLAP

    OVERLAP --> SCORE
    SCORE --> REVIEW
    REVIEW --> ATTRIBUTION
    ATTRIBUTION --> ENFORCEMENT

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Account Takeover Detection

### Detection Signals

| Signal | Normal | Compromised |
|---|---|---|
| Login location | Home/work area | New country/city |
| Device | Known devices | New device fingerprint |
| Login time | Regular hours | Unusual hours |
| Behavior post-login | Normal browsing | Bulk data export, password change |
| Session duration | Gradual | Burst then abandon |
| Credential change | Rare, with 2FA | Immediate after login |

### Detection Pipeline

```python
class AccountTakeoverDetector:
    def score_login(self, login_event, user_profile):
        signals = []

        # Geographic anomaly
        if login_event.country not in user_profile.common_countries:
            signals.append(('geo_anomaly', 0.7))

        # New device
        if login_event.device_id not in user_profile.known_devices:
            signals.append(('new_device', 0.5))

        # Impossible travel
        last_login = user_profile.last_login
        if self.impossible_travel(last_login, login_event):
            signals.append(('impossible_travel', 0.95))

        # Credential stuffing pattern
        if self.credential_stuffing_pattern(login_event):
            signals.append(('credential_stuffing', 0.8))

        # Post-login behavior
        if self.suspicious_post_login_actions(login_event):
            signals.append(('suspicious_actions', 0.6))

        return self.aggregate_signals(signals)
```

---

## Graph-Based Detection

### Community Detection Algorithms

| Algorithm | Use Case | Complexity |
|---|---|---|
| Louvain | Large-scale community detection | O(n log n) |
| Label propagation | Fast, incremental | O(n + m) |
| Spectral clustering | High-quality clusters | O(n³) |
| GNN-based | Learn representations | O(n * d * L) |

### Graph Anomaly Detection

| Technique | What It Finds |
|---|---|
| Degree anomaly | Nodes with unusual connection count |
| Edge weight anomaly | Unusual transaction volumes |
| Subgraph pattern | Known fraud ring topologies |
| Temporal edge anomaly | Sudden burst of new connections |

---

## ML + Manual Review Pipeline

### Tiered Enforcement

| Tier | Confidence | Action | Human Involvement |
|---|---|---|---|
| T1 | Very high (>0.95) | Auto-suspend | Post-hoc audit |
| T2 | High (0.8-0.95) | Limit functionality | Review within 24h |
| T3 | Medium (0.5-0.8) | Challenge (CAPTCHA/2FA) | Review on failure |
| T4 | Low (0.2-0.5) | Monitor, flag for sweep | Batch review |
| T5 | Very low (<0.2) | No action | N/A |

### Reviewer Tools

| Tool | Purpose |
|---|---|
| Account timeline | Full activity history |
| Network graph viewer | Connected accounts and entities |
| Content comparison | Side-by-side duplicate detection |
| Bulk action | Suspend/enforce multiple accounts |
| Feedback loop | Label outcomes for model retraining |

---

## Adversarial Arms Race

### Attack Evolution

```mermaid
graph LR
    A1[Simple Bots] -->|Detection improved| A2[Residential Proxies]
    A2 -->|Detection improved| A3[Human CAPTCHA Solvers]
    A3 -->|Detection improved| A4[Real Device Farms]
    A4 -->|Detection improved| A5[Aged Accounts]
    A5 -->|Detection improved| A6[Mixed Human-Bot]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Defense Strategies

| Strategy | Description |
|---|---|
| Multi-signal fusion | Harder to fake many signals simultaneously |
| Graph analysis | Difficult to fake network structure |
| Temporal analysis | Long-term behavioral patterns |
| Active probing | Dynamically challenge suspicious accounts |
| Honeypots | Hidden signals that bots reveal |
| Continuous learning | Model refresh on adversarial feedback |

---

## Interview Tips

### What Interviewers Look For

| Dimension | Strong Answer Includes |
|---|---|
| Threat modeling | Clear taxonomy of attack types and severity |
| Layered defense | Multiple detection stages, not one model |
| Latency trade-offs | Registration-time vs. post-registration detection |
| Scale | Graph processing at billions of nodes |
| Adversarial thinking | How attackers adapt, how defenses evolve |
| Human-in-the-loop | When to auto-enforce vs. human review |

### Common Follow-Up Questions

1. **"How do you handle aged accounts that look legitimate?"**

   Long-term behavioral baseline, graph analysis of account's network, activity pattern shifts, retrospective sweeps.

2. **"What's the trade-off between blocking bots and blocking legitimate users?"**

   Graduated enforcement (challenge before block), A/B testing impact on user growth, VIP exemptions, appeal process.

3. **"How do you detect coordinated behavior at scale?"**

   Approximate algorithms (LSH for content similarity, streaming community detection), hierarchical detection (coarse then fine), sampling strategies.

4. **"How do you prevent your own system from being gamed?"**

   Feature obfuscation (don't reveal which signals matter), adversarial training, multiple independent models, human oversight.

### Key Metrics

| Metric | Definition | Target |
|---|---|---|
| Fake account rate | % of new accounts that are fake | <1% |
| Bot detection precision | % of flagged accounts that are truly bots | >95% |
| Bot detection recall | % of bots that are caught | >90% |
| Time to detection | Avg time from creation to flagging | <24 hours |
| Legitimate user impact | % of real users incorrectly challenged | <0.1% |
| Campaign detection rate | % of coordinated campaigns caught | >80% |

---

## Summary

Account integrity requires a layered defense: (1) registration-time detection using device, network, and behavioral signals, (2) ongoing behavioral monitoring for account takeover and pivots, (3) graph-based coordinated behavior detection, and (4) a tiered enforcement pipeline with human review for uncertain cases. The key insight is that no single signal is sufficient — attackers can fake any individual feature, but faking network structure, temporal patterns, and behavioral consistency simultaneously is much harder. Design for the adversarial case, not the average case.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is graph-based detection particularly effective against coordinated inauthentic behavior?", "options": ["Graph analysis is computationally cheap", "Faking individual features is easy for attackers, but faking network structure (connections, timing patterns, and behavioral consistency) simultaneously is much harder", "Graphs can only detect simple bot networks", "Graph detection does not require labeled training data"], "correct": 1, "explanation": "Attackers can fake device fingerprints, IP addresses, and individual behavioral signals, but creating realistic network structure across hundreds of fake accounts while maintaining consistent temporal and behavioral patterns is significantly more difficult. Multi-signal graph analysis exploits this asymmetry."}, {"question": "What is the key principle behind tiered enforcement for account integrity?", "options": ["All flagged accounts should be immediately suspended", "Confidence levels determine actions: very high confidence auto-suspends, high confidence limits functionality, medium confidence triggers challenges like CAPTCHA, and low confidence goes to batch review", "Only human reviewers should make enforcement decisions", "Machine learning models should never be used for automated enforcement"], "correct": 1, "explanation": "Graduated enforcement balances detection speed with false positive costs. Auto-suspension at >0.95 confidence catches obvious bots instantly. CAPTCHA challenges at 0.5-0.8 confidence verify uncertain cases without blocking legitimate users. This ensures <0.1% impact on legitimate users while catching >90% of bots."}, {"question": "What signal is most indicative of account takeover detection?", "options": ["User changed their profile picture", "Impossible travel detection where a login occurs from a new country within minutes of the previous login from a different location", "User posted more content than usual", "User changed their email address"], "correct": 1, "explanation": "Impossible travel is a very strong signal (0.95 weight) because it is physically impossible for a user to log in from two distant locations within a short time window. Combined with new device fingerprint and credential stuffing patterns, it provides high-confidence detection of compromised accounts."}, {"question": "How does the adversarial arms race evolve in account integrity?", "options": ["Attackers always use the same techniques", "Attackers progressively adapt from simple bots to residential proxies, human CAPTCHA solvers, real device farms, aged accounts, and mixed human-bot operations as each defense layer is deployed", "Defenders can permanently solve bot detection", "The arms race only affects large platforms"], "correct": 1, "explanation": "Each defensive improvement forces attackers to evolve. Simple bots trigger CAPTCHA, so attackers use residential proxies. CAPTCHA solving services defeat challenges, so defenders use behavioral analysis. Device farms defeat behavioral analysis, so defenders use graph analysis. This cycle requires continuous model refresh and multi-signal fusion."}, {"question": "What is the most effective approach for detecting aged fake accounts that look legitimate?", "options": ["Only checking registration-time signals", "Long-term behavioral baseline analysis combined with graph analysis of the account network and detection of activity pattern shifts", "Accounts older than 30 days are always legitimate", "Relying solely on content analysis"], "correct": 1, "explanation": "Aged accounts that have accumulated apparent legitimacy require longitudinal analysis. Comparing current behavior against the account long-term baseline detects shifts, while graph analysis reveals suspicious network connections. Retrospective sweeps can identify clusters of aged accounts that were created together and behave similarly."}]'></div>

<div class="flashcard-deck" data-deck-id="account-integrity" data-cards='[{"front": "What patterns reveal bot accounts during registration?", "back": "Same device fingerprint, same IP range, accounts created in bursts (e.g., 3 AM), all following the same accounts seconds after creation. These behavioral fingerprints are detectable at registration time."}, {"front": "What is the layered detection approach for account integrity?", "back": "Layer 1: Real-time rules (rapid signup rate, IP blacklists). Layer 2: ML classifiers (behavioral features, device graph). Layer 3: Graph analysis (sybil detection, coordinated behavior detection). Layer 4: Human review for appeals."}, {"front": "How does graph analysis detect coordinated inauthentic behavior?", "back": "Build a graph of accounts, devices, IPs, and interactions. Sybil detection finds dense subgraphs with suspicious connection patterns (many accounts connected to few devices). Community detection identifies coordinated action."}, {"front": "What features are used for real-time bot detection?", "back": "Account age, email domain reputation, device fingerprint, IP reputation, account creation rate, verification status, profile completeness, and behavioral velocity (actions per minute)."}, {"front": "How are fake accounts detected through their activity patterns?", "back": "Bots show uniform inter-arrival times, repetitive actions, predictable scrolling, and engagement with specific targets. ML models trained on human vs. bot behavioral distributions detect these patterns."}, {"front": "What is the challenge with adversarial adaptation in bot detection?", "back": "Bot operators study detection signals and modify behavior. The system must continuously retrain on newly discovered bot patterns, use randomized inspection, and maintain a feature arms race."}, {"front": "How does account integrity handle legitimate users who share devices?", "back": "Device-based signals must account for families and shared computers. Solutions include IP diversity scoring, trust-based reputation for shared devices, and allowing appeals for legitimate multi-user scenarios."}]'></div>
