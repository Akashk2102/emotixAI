"""
Emotix AI - LangChain Emotional Agent Layer
Orchestrates multi-step agentic responses connecting real-time facial emotion predictions
with empathetic conversational context and wellness tools.
"""

import os
from typing import Dict, List, Any, Optional
from config.settings import settings
from src.agent.prompts import SYSTEM_EMOTIONAL_PROMPT, EMOTION_GUIDANCE_MAP
from src.agent.tools import run_grounding_exercise, run_cognitive_reframing, run_celebration_booster


class EmotionalAgent:
    """
    LangChain-integrated empathetic conversational agent.
    Performs multi-step orchestration:
    1. Emotion Context Injection: Evaluates current face expression probabilities.
    2. Tool Trigger Evaluation: Dispatches therapeutic grounding or celebration tools.
    3. Contextual Dialogue Generation: Generates an empathetic response via ChatOpenAI (or local fallback).
    4. Memory State: Persists conversation turns.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.7
    ) -> None:
        self.api_key = api_key or settings.OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model_name or settings.OPENAI_MODEL
        self.temperature = temperature
        self.chat_history: List[Dict[str, str]] = []
        
        # Initialize LangChain LLM if credentials are present
        self.llm = None
        if self.api_key:
            try:
                from langchain_community.chat_models import ChatOpenAI
                self.llm = ChatOpenAI(
                    openai_api_key=self.api_key,
                    model_name=self.model_name,
                    temperature=self.temperature
                )
            except Exception as e:
                print(f"[Emotix AI Agent] Could not initialize ChatOpenAI ({e}). Falling back to local empathetic engine.")

    def _format_history(self) -> str:
        """Formats the last 5 turns of conversation history."""
        if not self.chat_history:
            return "No previous history."
        lines = []
        for msg in self.chat_history[-6:]:
            lines.append(f"{msg['role'].capitalize()}: {msg['content']}")
        return "\n".join(lines)

    def _determine_tool(self, emotion: str, confidence: float, user_text: str) -> Optional[Dict[str, Any]]:
        """
        Agentic Step 1: Multi-step tool decision.
        Decides whether to invoke a grounding or celebration tool based on emotion & user text.
        """
        text_lower = user_text.lower()
        if emotion in ["Fear", "Sad"] and (confidence > 0.45 or "anxious" in text_lower or "panic" in text_lower or "overwhelmed" in text_lower):
            return run_grounding_exercise(technique="5-4-3-2-1")
        elif emotion == "Angry" and (confidence > 0.45 or "mad" in text_lower or "furious" in text_lower or "stressed" in text_lower):
            return run_grounding_exercise(technique="box-breathing")
        elif emotion == "Happy" and (confidence > 0.5 or "won" in text_lower or "passed" in text_lower or "great" in text_lower):
            return run_celebration_booster(emotion=emotion)
        elif "reframe" in text_lower or "perspective" in text_lower:
            return run_cognitive_reframing(emotion=emotion)
        return None

    def _generate_fallback_response(
        self,
        user_message: str,
        emotion: str,
        confidence: float,
        tool_result: Optional[Dict[str, Any]]
    ) -> str:
        """
        Local Empathetic Generator: Executes when OpenAI API key is not configured.
        Guarantees 100% offline functionality out of the box with zero setup friction!
        """
        greeting = {
            "Happy": f"I love seeing that bright, positive energy ({confidence:.0%} Happy)!",
            "Sad": f"I sense you might be carrying something heavy right now ({confidence:.0%} Sad). I'm right here with you.",
            "Angry": f"I notice tension in your expression ({confidence:.0%} Angry). It is completely valid to feel frustrated.",
            "Fear": f"I can see a bit of uneasiness in your face ({confidence:.0%} Fear/Anxiety). Take a slow, gentle breath.",
            "Surprise": f"That seems to have caught you off guard ({confidence:.0%} Surprise)!",
            "Disgust": f"I notice a strong reaction of discomfort ({confidence:.0%} Disgust).",
            "Neutral": "I am here, tuned in and listening carefully."
        }.get(emotion, "I am listening with care.")

        if tool_result:
            tool_name = tool_result.get("tool_name", "Tool")
            if "instructions" in tool_result:
                steps = "\n".join(tool_result["instructions"])
                return f"{greeting} {user_message and 'Regarding what you shared: '}Let's try a quick grounding exercise together:\n\n**{tool_name}**:\n{steps}\n\nHow does your body feel as you try this?"
            elif "prompts" in tool_result:
                steps = "\n".join(tool_result["prompts"])
                return f"{greeting}\n\n**{tool_name}**:\n{steps}\n\nTell me more about what went well!"

        # Conversational reflection
        dialogue = {
            "Happy": f"{greeting} What is bringing you the most fulfillment or joy today?",
            "Sad": f"{greeting} You don't have to carry it alone. Do you want to talk about what's on your mind, or would you prefer a peaceful distraction?",
            "Angry": f"{greeting} When anger arises, it often points to a boundary being crossed. What happened?",
            "Fear": f"{greeting} Remember that you are safe in this present moment. Would you like to break the problem into smaller, manageable pieces?",
            "Surprise": f"{greeting} Did something unexpected just happen? Tell me what took you by surprise!",
            "Disgust": f"{greeting} What feels out of alignment or uncomfortable right now?",
            "Neutral": f"{greeting} What's on your mind right now? I'm ready to dive into whatever you'd like to explore."
        }.get(emotion, f"{greeting} How can I best support you today?")

        return dialogue

    def orchestrate_response(
        self,
        user_input: str,
        detected_emotion: str,
        confidence: float,
        probabilities: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Full Multi-Step API Orchestration:
        1. Evaluates emotional context and tool triggers.
        2. Compiles contextual history.
        3. Queries LLM (or fallback engine).
        4. Updates memory and returns structured response.
        """
        # Step 1: Tool trigger decision
        tool_executed = self._determine_tool(detected_emotion, confidence, user_input)

        # Step 2: Memory & Prompt preparation
        history_str = self._format_history()
        probs_str = ", ".join([f"{k}: {v:.1%}" for k, v in probabilities.items()])

        # Step 3: Response Generation
        agent_reply = ""
        if self.llm:
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                tool_context = f"\nTool executed: {tool_executed['tool_name']}" if tool_executed else ""
                prompt = SYSTEM_EMOTIONAL_PROMPT.format(
                    detected_emotion=detected_emotion,
                    confidence=confidence,
                    probabilities=probs_str,
                    history=history_str + tool_context,
                    user_input=user_input
                )
                response = self.llm.invoke([
                    SystemMessage(content=prompt),
                    HumanMessage(content=user_input)
                ])
                agent_reply = response.content
            except Exception as e:
                print(f"[Emotix AI Agent] Error calling ChatOpenAI ({e}). Using local engine.")
                agent_reply = self._generate_fallback_response(user_input, detected_emotion, confidence, tool_executed)
        else:
            agent_reply = self._generate_fallback_response(user_input, detected_emotion, confidence, tool_executed)

        # Step 4: Update Conversation State
        self.chat_history.append({"role": "user", "content": user_input})
        self.chat_history.append({"role": "assistant", "content": agent_reply})

        return {
            "reply": agent_reply,
            "detected_emotion": detected_emotion,
            "confidence": round(confidence, 4),
            "tool_triggered": tool_executed.get("tool_name") if tool_executed else None,
            "tool_data": tool_executed,
            "turns_count": len(self.chat_history) // 2
        }

    def reset_memory(self) -> None:
        """Clears conversational state."""
        self.chat_history.clear()
