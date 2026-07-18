---
title: "Voice Agents"
tags:
  - agentic-systems
  - voice
  - real-time
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Voice Agents

## TL;DR

Voice agents add real-time bidirectional audio to the agent stack — a fundamentally more complex architecture than text-only agents. Four components must operate concurrently with sub-second latency: **speech-to-text** (STT), **LLM inference**, **text-to-speech** (TTS), and **voice activity detection** (VAD). The critical design challenge is the **interruption model** — a user can speak at any time, including while the agent is responding, which forces real-time state management. Two frameworks dominate: **Pipecat** (Daily's open-source framework, abstracts STT/TTS/LLM into pipelines) and **LiveKit Agents** (WebRTC-based, provides turn detection and voice pipeline). The hard problems are echo cancellation, barge-in handling, emotion-aware TTS, and maintaining conversation state across interruptions.

**Interview key**: Design a real-time voice agent architecture, explain the interruption handling strategy, and compare Pipecat vs. LiveKit.

???+ eli5 "🧸 Explain Like I'm 5"
    A voice agent is like talking to someone on the phone who can also look things up for you. You talk, they listen (STT), think about what to say (LLM), and then talk back (TTS). The tricky part is that you might interrupt them while they're talking, and they have to stop, listen to your interruption, and then answer the new thing you said. This is much harder than typing messages because timing matters.

---

## Intuition — The Walkie-Talkie vs. Phone Analogy

Text-based agents are walkie-talkies: one person talks at a time, you wait for your turn, and there's no ambiguity about who's speaking. Voice agents are phone calls: both parties can talk at the same time, interruptions happen naturally, and silence can mean thinking, waiting, or a dropped connection.

Real-time voice requires:
- **Continuous processing**: STT runs on audio chunks, not complete utterances
- **Interruption handling**: The agent must detect when the user interrupts and stop its own TTS
- **Turn management**: Natural endpoints in conversation (pauses, intonation) signal turn changes
- **State preservation**: An interruption doesn't reset the conversation — the agent remembers what it was saying

```mermaid
flowchart TD
    subgraph Input["Input Pipeline"]
        MIC[Microphone Audio] --> VAD[Voice Activity Detection]
        VAD --> STT[Speech-to-Text]
        STT --> BUFFER[Utterance Buffer]
    end

    subgraph Processing["Processing Pipeline"]
        BUFFER --> LLM[LLM Inference]
        LLM --> FUNC[Function Calls]
        FUNC --> LLM
    end

    subgraph Output["Output Pipeline"]
        LLM --> TTS[Text-to-Speech]
        TTS --> PLAY[Audio Playback]
        VAD -->|Interrupt detected| INT[Interrupt Handler]
        INT -.-> TTS
        INT -.-> PLAY
    end

    LLM -->|Streaming tokens| TTS

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Core Components

| Component | Function | Latency Budget | Examples |
|---|---|---|---|
| **VAD** | Detect when human speech starts/stops | <100ms | Silero VAD, WebRTC VAD |
| **STT** | Convert speech to text | <500ms | Whisper, Deepgram, AssemblyAI |
| **LLM** | Generate response text | <1000ms | GPT-4o, Claude, Gemini |
| **TTS** | Convert text to speech | <500ms | ElevenLabs, Cartesia, OpenAI TTS |
| **Total** | End-to-end voice-to-voice | <2s | — |

### 2. Interruption (Barge-In) Handling

The most complex part of voice agents. When the user speaks while the agent is responding:

```python
def handle_interruption():
    # 1. VAD detects speech while agent is speaking
    user_started_speaking = vad.is_speech(current_audio_chunk)

    if user_started_speaking and agent_is_speaking:
        # 2. Stop TTS immediately
        tts.stop()

        # 3. Save what was already generated (partial response)
        partial_response = llm.buffer_pending_output()

        # 4. Send user's speech to STT
        user_text = stt.transcribe(user_audio_buffer)

        # 5. Re-prompt LLM with: original context + partial response + user interruption
        llm.resume_with_interruption(user_text, partial_response)
```

The interruption handler must:
1. **Stop output** — kill TTS playback instantly (no "finishing the sentence")
2. **Buffer input** — start collecting user speech from the moment of interruption
3. **Merge context** — feed the interrupted response + new user input back to the LLM so it can seamlessly continue

### 3. Turn Detection

Natural conversation doesn't have explicit "submit" buttons. The agent must detect when the user has finished speaking:

- **Silence-based**: No speech for N milliseconds (400-800ms typical)
- **Endpoint detection**: ML model trained on natural turn transitions
- **Hybrid**: Silence threshold with ML confidence scoring

```python
# Pipecat-style turn detection
class TurnDetector:
    def __init__(self, silence_ms=500):
        self.silence_threshold_ms = silence_ms
        self.last_speech_time = None

    def on_audio_chunk(self, chunk, is_speech):
        if is_speech:
            self.last_speech_time = time.now()
            return "speaking"

        silence_duration = time.now() - self.last_speech_time
        if silence_duration > self.silence_threshold_ms:
            return "turn_complete"
        return "waiting"
```

### 4. Pipecat Architecture

Pipecat models the voice pipeline as connected processing stages:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.services.deepgram import DeepgramSTTService
from pipecat.services.elevenlabs import ElevenLabsTTSService
from pipecat.services.openai import OpenAILLMService
from pipecat.transports.network.fastapi_websocket import FastAPIWebsocketTransport

pipeline = Pipeline([
    FastAPIWebsocketTransport(),           # Audio transport
    DeepgramSTTService(api_key="..."),     # Speech → text
    OpenAILLMService(model="gpt-4o"),      # Text → response
    ElevenLabsTTSService(voice_id="..."),  # Response → speech
])
```

### 5. LiveKit Agents Architecture

LiveKit provides a WebRTC-based framework with built-in turn detection:

```python
from livekit.agents import VoicePipelineAgent, AutoSubscribe
from livekit.plugins import deepgram, openai, elevenlabs

agent = VoicePipelineAgent(
    vad=...,
    stt=deepgram.STT(),
    llm=openai.LLM(model="gpt-4o"),
    tts=elevenlabs.TTS(),
    allow_interruptions=True,  # Enable barge-in
    min_endpointing_delay=0.5,  # 500ms silence = turn end
)

@agent.on("user_started_speaking")
def on_interruption(ctx):
    ctx.agent.say("Let me stop there — what were you asking?")

agent.start(room)
```

---

## Key Equations

### Voice Agent Latency Budget

End-to-end latency for a voice interaction:

$$L_{\text{total}} = L_{\text{VAD}} + L_{\text{STT}} + L_{\text{LLM}} + L_{\text{TTS}}$$

<!-- eli5-skip: explained in prose above -->

Each component must be minimized independently. The human perception threshold for real-time conversation is $\sim 200\text{ms}$ — anything above 500ms feels laggy.

| Symbol | Meaning | Target |
|---|---|---|
| $L_{\text{VAD}}$ | Voice activity detection | <100ms |
| $L_{\text{STT}}$ | Speech-to-text | <300ms |
| $L_{\text{LLM}}$ | LLM first-token latency | <500ms |
| $L_{\text{TTS}}$ | Text-to-speech first-audio | <200ms |

**Mini-example:** Deepgram STT (250ms) + GPT-4o streaming (400ms first token) + ElevenLabs TTS (150ms) = 800ms total. Under 1 second — acceptable. Add 500ms for network and processing overhead and you hit 1.3s — noticeably laggy.

???+ eli5 "🧸 Explain Like I'm 5"
    When you speak to a voice agent, four things happen in sequence: (1) detecting that you started speaking, (2) turning your speech into words, (3) thinking of an answer, (4) turning the answer into speech. Each step takes time. If all four steps together take longer than 2 seconds, the conversation feels awkward — like a bad phone connection.

### Interruption Recovery Cost

The cost of handling an interruption in additional LLM inference:

$$C_{\text{interrupt}} = C_{\text{partial}} + C_{\text{re-prompt}}$$

<!-- eli5-skip: explained in prose above -->

where $C_{\text{partial}}$ is the cost of tokens already generated before interruption, and $C_{\text{re-prompt}}$ is the cost of re-running with interruption context.

| Symbol | Meaning |
|---|---|
| $C_{\text{partial}}$ | Tokens generated (and discarded) before interruption |
| $C_{\text{re-prompt}}$ | Tokens for the re-prompt with merged context |

**Mini-example:** Agent generated 200 tokens (promising they'll be discarded), user interrupted with 50 tokens. Re-prompt cost: 250 tokens of input + new response. Wasted: 200 tokens of generation + the LLM call overhead. Frequent interruptions can double your token spend.

???+ eli5 "🧸 Explain Like I'm 5"
    If you interrupt someone while they're talking, the words they already said are forgotten. The voice agent does the same — it throws away the unfinished answer and starts fresh with what you said. This costs extra because it wasted time on the first answer and now has to think again. If you interrupt a lot, the agent spends most of its time restarting instead of answering.

---

## Code Implementation

### Real-Time Voice Agent with Interruption Handling

```python
import asyncio
from typing import AsyncGenerator
from openai import AsyncOpenAI

class VoiceAgent:
    def __init__(self, model="gpt-4o"):
        self.client = AsyncOpenAI()
        self.model = model
        self.conversation_history = []
        self.agent_is_speaking = False
        self.partial_response = ""

    async def process_audio_stream(
        self, audio_chunks: AsyncGenerator[bytes, None]
    ) -> AsyncGenerator[bytes, None]:
        """Process incoming audio and stream response audio."""
        utterance_buffer = []

        async for chunk in audio_chunks:
            is_speech = self._detect_speech(chunk)

            if is_speech:
                utterance_buffer.append(chunk)

                # Check for interruption
                if self.agent_is_speaking:
                    await self._handle_interruption(chunk)

            elif self._is_turn_complete(utterance_buffer):
                # Process full utterance
                text = await self._transcribe(b"".join(utterance_buffer))
                utterance_buffer.clear()

                response_text = await self._generate_response(text)

                async for audio_chunk in self._synthesize(response_text):
                    yield audio_chunk

    async def _handle_interruption(self, audio_chunk: bytes):
        """Handle user interrupting the agent."""
        self.agent_is_speaking = False

        # Stop TTS (in production, sends stop signal to TTS engine)
        await self._stop_tts()

        # Save partial response for context
        self.partial_response = self._current_generation

        # Re-prompt LLM with interruption context
        user_interruption = await self._transcribe_async(audio_chunk)
        self.conversation_history.append({
            "role": "user",
            "content": f"[Interrupted] {user_interruption}",
        })

    async def _generate_response(self, text: str) -> str:
        self.conversation_history.append({"role": "user", "content": text})

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "system",
                "content": "You are a voice agent. Keep responses concise (2-3 sentences)."
            }] + self.conversation_history[-10:],  # Last 10 turns
            stream=True,
        )

        full_response = ""
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_response += delta
            yield delta

        self.conversation_history.append({
            "role": "assistant",
            "content": full_response,
        })

    def _detect_speech(self, audio_chunk: bytes) -> bool:
        # Use Silero VAD or WebRTC VAD
        return True  # Simplified

    def _is_turn_complete(self, buffer: list) -> bool:
        # Check for 500ms silence
        return len(buffer) > 0

# Usage with Pipecat-style pipeline
async def main():
    agent = VoiceAgent()
    # Connect to WebSocket audio transport
    async for response_audio in agent.process_audio_stream(get_microphone_stream()):
        await play_audio(response_audio)

asyncio.run(main())
```

---

## Interview Angle

Interviewers probe voice agents to test your understanding of real-time systems and the unique challenges of bidirectional audio.

!!! info "What Interviewers Want to Hear"
    - **Pipeline architecture**: STT → LLM → TTS with parallel processing. Each stage has independent latency budgets.
    - **Interruption handling**: The most critical design element. Stop output, buffer input, merge context.
    - **Framework awareness**: Know Pipecat vs. LiveKit trade-offs (open-source flexibility vs. WebRTC performance).

**Common question phrasings:**

1. "Design a real-time voice agent for a customer support phone line."
2. "How do you handle a user interrupting the agent mid-response?"
3. "Compare Pipecat and LiveKit Agents for building a voice agent."
4. "What audio processing challenges does a voice agent face beyond STT and TTS?"
5. "How do you maintain conversation state across interruptions in a voice call?"
6. "Design the latency budget for a voice agent. What happens when total latency exceeds 2 seconds?"
7. "How would you handle multiple speakers (conference call) in a voice agent?"
8. "What metrics would you use to evaluate voice agent quality?"

## Common Mistakes

- **No interruption handling**: The agent keeps talking over the user. Essential for any production voice agent — users WILL interrupt.
- **Blocking pipeline**: STT waits for the user to stop talking before starting LLM inference. Use streaming STT and start LLM on partial transcripts.
- **Ignoring acoustic echo**: The agent hears its own voice from the speaker. Implement acoustic echo cancellation (AEC) — WebRTC provides this.
- **Too long responses**: LLM generates 500-word essays. Voice responses should be 2-3 sentences. Set max token limits and prompt for conciseness.
- **No endpointing errors**: 200ms silence threshold = constant interruptions. 2000ms = awkward pauses. Tune per user and context.
- **State loss on interruption**: Interruption resets the conversation state. Persist state and merge interrupted context with new input.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — Voice agents use the ReAct pattern internally but add real-time audio layers.
- **Related:** [Tool Use](tool-use.md) — Voice agents need tools designed for async execution (no blocking on long operations).
- **Related:** [Human-in-the-Loop](human-in-the-loop.md) — Voice agents have unique human-in-the-loop patterns (barge-in as implicit escalation).
- **Next:** [Agent Benchmarks](agent-benchmarks.md) — How to evaluate voice agent quality beyond text-based benchmarks.
- **Resources:** [Pipecat](https://github.com/pipecat-ai/pipecat) — [LiveKit Agents](https://github.com/livekit/agents)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most critical design challenge in real-time voice agents that text-based agents do not face?", "options": ["Token limits", "Interruption handling — the user can speak at any time, including while the agent is responding", "Tool selection", "Model selection"], "correct": 1, "explanation": "In text-based agents, turns are explicit — the user submits a message and waits for a response. In voice, the user can interrupt at any time. The agent must detect the interruption, stop TTS, buffer the input, and re-prompt the LLM with the merged context. This is the hardest problem in voice agent design."}, {"question": "What is the latency budget for a real-time voice agent to feel natural to a human?", "options": ["Under 10 seconds", "Under 2 seconds total end-to-end", "Under 100ms", "Latency doesn&#39;t matter for voice agents"], "correct": 1, "explanation": "The human perception threshold for real-time conversation is around 200ms per turn. Total pipeline latency (VAD + STT + LLM first token + TTS first audio) should stay under 2 seconds to avoid feeling laggy. Each component has individual budgets: VAD <100ms, STT <300ms, LLM <500ms, TTS <200ms."}, {"question": "How do Pipecat and LiveKit Agents differ in their approach to voice agents?", "options": ["Pipecat is open-source pipeline framework; LiveKit Agents is WebRTC-based with built-in turn detection", "Pipecat is for text-only agents", "LiveKit Agents doesn&#39;t support interruption handling", "They are the same framework with different names"], "correct": 0, "explanation": "Pipecat (by Daily) provides an open-source pipeline abstraction — connect STT, LLM, TTS services as pipeline stages. LiveKit Agents provides a WebRTC-based framework with built-in VAD, turn detection, and room management. Pipecat is more flexible for custom pipelines; LiveKit has better WebRTC-native performance."}, {"question": "What should happen when a user interrupts the agent mid-response?", "options": ["The agent finishes its current sentence before listening", "The agent stops TTS immediately, buffers the user&#39;s input, and re-prompts the LLM with the interruption context", "The agent ignores the interruption and continues", "The agent restarts the entire conversation"], "correct": 1, "explanation": "The correct interruption flow: (1) stop TTS playback instantly, (2) buffer the user&#39;s incoming speech, (3) save the partial response for context, (4) transcribe the interruption, (5) re-prompt the LLM with original context + partial response + interruption, (6) generate a new response that seamlessly addresses the interruption."}, {"question": "What audio processing technology is essential for preventing the agent from hearing its own voice?", "options": ["Voice activity detection", "Acoustic echo cancellation (AEC)", "Noise suppression", "Beamforming"], "correct": 1, "explanation": "Acoustic echo cancellation removes the agent&#39;s own voice from the microphone input. Without AEC, the agent would hear its own TTS output as if the user were speaking, causing feedback loops. WebRTC provides built-in AEC. VAD detects speech, AEC ensures that detected speech is the user, not the agent itself."}]'></div>

