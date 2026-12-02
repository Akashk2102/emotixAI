"""
Emotix AI - Agentic Emotional Tools
Provides specialized therapeutic and wellness tools orchestrated by the LangChain agent.
"""

from typing import Dict, Any


def run_grounding_exercise(technique: str = "5-4-3-2-1") -> Dict[str, Any]:
    """
    Executes a sensory grounding exercise to alleviate anxiety, panic, or intense emotion.
    """
    if technique == "box-breathing" or technique == "4-7-8":
        return {
            "tool_name": "Box Breathing (4-4-4-4)",
            "category": "nervous_system_regulation",
            "instructions": [
                "1. Inhale slowly through your nose for 4 seconds.",
                "2. Hold your breath gently for 4 seconds.",
                "3. Exhale completely through your mouth for 4 seconds.",
                "4. Rest empty for 4 seconds. Repeat for 3 cycles."
            ]
        }
    else:
        return {
            "tool_name": "5-4-3-2-1 Sensory Grounding",
            "category": "anxiety_deescalation",
            "instructions": [
                "Look around your room right now and identify:",
                "• 5 things you can SEE",
                "• 4 things you can physically TOUCH or FEEL against your skin",
                "• 3 things you can HEAR",
                "• 2 things you can SMELL",
                "• 1 thing you can TASTE or 1 positive thing you appreciate about yourself."
            ]
        }


def run_cognitive_reframing(emotion: str, issue: str = "") -> Dict[str, Any]:
    """
    Assists in cognitive restructuring: separates emotional reaction from evidence.
    """
    return {
        "tool_name": "Cognitive Reframer",
        "category": "cognitive_behavioral_support",
        "steps": [
            "1. Event: Notice the trigger without judgment.",
            "2. Automatic Thought: What story is your brain telling you right now?",
            "3. Balanced View: What would you tell your closest friend in this exact situation?"
        ]
    }


def run_celebration_booster(emotion: str = "Happy") -> Dict[str, Any]:
    """
    Anchors positive experiences and dopamine through savoring techniques.
    """
    return {
        "tool_name": "Celebration & Joy Savoring",
        "category": "positive_reinforcement",
        "prompts": [
            "• Take 10 seconds to really feel this win in your body.",
            "• What small personal strength made this moment possible?",
            "• How can you treat yourself or mark this moment today?"
        ]
    }


# Tool Dispatcher
AVAILABLE_TOOLS = {
    "grounding": run_grounding_exercise,
    "reframing": run_cognitive_reframing,
    "celebration": run_celebration_booster,
}
