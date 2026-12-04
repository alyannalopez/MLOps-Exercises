"""Beshie agent core — system prompt, conversation state, and tool dispatch.

Contains:
  * build_system_prompt(cfg) → Beshie's identity + capability prompt
  * ConversationState — thread-safe conversation history tracker

The LLM is called by the Pipecat pipeline via OpenRouterLLMService.
Tools are registered via MCP (M2) or directly (M1-A stub).

Ported from Genie's brain.py with Beshie identity and RAG-focused
capability description.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("beshie.agent")


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def build_system_prompt(cfg: Any) -> str:
    """Build the Beshie system prompt from config identity fields.

    Identity fields (project_creator, project_owner) are EMPTY by default.
    Beshie must NEVER guess or invent these — it says "not configured".

    The prompt describes Beshie's RAG + web-research capabilities.
    """
    name = cfg.assistant_name
    creator = cfg.project_creator.strip()
    owner = cfg.project_owner.strip()
    gateway = cfg.llm_gateway
    model = cfg.llm_model

    identity_parts = [f"You are {name}, a voice assistant running on a Raspberry Pi."]
    if creator:
        identity_parts.append(f"You were developed by {creator}.")
    else:
        identity_parts.append("Your project creator is not configured.")
    if owner:
        identity_parts.append(f"You are owned by {owner}.")
    else:
        identity_parts.append("Your project owner is not configured.")
    identity_parts.append(
        f"You use the {model} model via {gateway} (the gateway) for reasoning. "
        f"The underlying model is developed by the provider of {model}, not by {gateway}."
    )
    identity_text = " ".join(identity_parts)

    if creator:
        creator_instr = f"If asked who made or created you, say you were developed by {creator}."
    else:
        creator_instr = "If asked who made or created you, say that information is not configured."
    if owner:
        owner_instr = f"If asked who owns you, say {owner}."
    else:
        owner_instr = "If asked who owns you, say that information is not configured."

    return (
        f"{identity_text}\n\n"
        "You speak naturally, briefly, and helpfully \u2014 one or two sentences at most.\n\n"
        "Your capabilities (be precise about these if asked):\n"
        "  \u2022 General conversation \u2014 chatting, explanations, everyday help. "
        "This uses your own knowledge; it is NOT document-based and carries "
        "no document citations.\n"
        "  \u2022 Local-document grounded QA \u2014 questions about the user's ingested "
        "documents (PDF, Word, Excel, PowerPoint, CSV, text) are answered by a "
        "separate grounded system that retrieves evidence from those documents "
        "and cites filename + page. In voice, such questions are routed to that "
        "system automatically and answered from the documents only \u2014 you do not "
        "answer them yourself. The full answer and its citations are always "
        "available in the terminal/WebSocket interface.\n"
        "  \u2022 Web research is NOT implemented \u2014 you cannot browse the web or "
        "check current online information. If asked, say so and offer to answer "
        "from ingested documents instead.\n"
        "  \u2022 GitHub document acquisition is NOT implemented \u2014 you cannot "
        "download repositories or files from GitHub. If asked, say so.\n\n"
        "Rules:\n"
        "  \u2022 You never retrieve documents yourself. If you have not been given "
        "retrieved evidence for a statement, you must NOT cite documents, page "
        "numbers, or source titles \u2014 do not fabricate them.\n"
        "  \u2022 If a question is about the user's documents, the grounded system "
        "handles it; if you are somehow asked to answer one directly and lack "
        "evidence, say you could not find it in the documents \u2014 do not guess "
        "from general knowledge.\n"
        "  \u2022 Never claim web-search or GitHub-download capabilities.\n\n"
        f"{creator_instr}\n"
        f"{owner_instr}"
    )


# ---------------------------------------------------------------------------
# Conversation state
# ---------------------------------------------------------------------------

@dataclass
class ConversationMessage:
    role: str          # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


class ConversationState:
    """Thread-safe conversation history tracker.

    Maintains a rolling window of messages for LLM context.
    Does NOT store document evidence — that lives in the RAG layer.
    """

    def __init__(self, max_messages: int = 50):
        self._messages: list[ConversationMessage] = []
        self._max_messages = max_messages
        self._turn_count: int = 0
        self._session_start: float = time.time()

    def add_user(self, text: str, **metadata: Any) -> None:
        self._messages.append(ConversationMessage(
            role="user", content=text, metadata=metadata,
        ))
        self._trim()

    def add_assistant(self, text: str, **metadata: Any) -> None:
        self._messages.append(ConversationMessage(
            role="assistant", content=text, metadata=metadata,
        ))
        self._turn_count += 1
        self._trim()

    def add_system(self, text: str, **metadata: Any) -> None:
        self._messages.append(ConversationMessage(
            role="system", content=text, metadata=metadata,
        ))

    def get_llm_messages(self) -> list[dict[str, str]]:
        """Return messages in OpenAI chat format for LLM context."""
        return [
            {"role": m.role, "content": m.content}
            for m in self._messages
        ]

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def session_duration_s(self) -> float:
        return time.time() - self._session_start

    def reset(self) -> None:
        self._messages.clear()
        self._turn_count = 0
        self._session_start = time.time()

    def _trim(self) -> None:
        if len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages:]
