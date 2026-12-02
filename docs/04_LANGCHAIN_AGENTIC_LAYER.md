# Emotix AI – LangChain Agentic Layer & Emotion Orchestration

## 1. What is an Emotion-Attuned Agent?

Traditional conversational bots treat user text in an emotional vacuum. If a user writes *"I'm fine"*, a traditional bot will take it at face value.
However, if **Emotix AI** detects a **Sad (87%)** facial expression with tearful or downcast eyes while reading *"I'm fine"*, the agent perceives the non-verbal incongruence and responds with deep empathy:
> *"I hear you saying that you're fine, but I notice a heavy sadness in your expression. You don't have to carry things alone—I'm here whenever you'd like to talk."*

---

## 2. Multi-Step Agentic Architecture

```
+-------------------------------------------------------------------------------+
|                       User Input: Text + Facial Stream                        |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STEP 1: Emotion Attribution & Confidence Assessment                           |
|   - Dominant Emotion: 'Fear' (Confidence: 74%)                                |
|   - Probabilities: {Fear: 0.74, Sad: 0.16, Neutral: 0.10}                     |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STEP 2: Tool Evaluation & Dispatch                                            |
|   - If Fear / High Anxiety  ---> Dispatch: 5-4-3-2-1 Grounding Tool           |
|   - If Anger / Frustration  ---> Dispatch: Box-Breathing (4-4-4-4) Tool       |
|   - If Joy / Accomplishment ---> Dispatch: Celebration & Joy Savoring Tool    |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STEP 3: Prompt Synthesis with Conversational Memory                           |
|   - Combines ConversationBufferMemory + Emotion Context + Tool Output         |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STEP 4: LLM Generation (OpenAI / Built-in Offline Fallback)                   |
|   - Emits emotionally attuned response with actionable therapeutic guidance   |
+-------------------------------------------------------------------------------+
```

---

## 3. Tool Implementation Details

### 1. 5-4-3-2-1 Sensory Grounding:
Brings nervous system arousal down by anchoring cognitive focus into the sensory environment:
- 5 things you can SEE
- 4 things you can TOUCH
- 3 things you can HEAR
- 2 things you can SMELL
- 1 thing you can TASTE

### 2. Box Breathing (4-4-4-4):
Activates the parasympathetic nervous system via the vagus nerve:
- Inhale 4s -> Hold 4s -> Exhale 4s -> Hold empty 4s.

### 3. Joy Savoring & Celebration:
Anchors dopamine and positive neuroplasticity when the user displays genuine joy or accomplishment.

---

## 4. Built-in Offline Fallback Engine

Emotix AI does **not** hard-require a paid OpenAI API key to function. If `OPENAI_API_KEY` is omitted:
- The system automatically triggers the internal rule-based empathetic reasoning engine.
- Generates tailored, compassionate guidance and triggers all tools cleanly.
- Enables 100% offline development, testing, and university demonstrations.
