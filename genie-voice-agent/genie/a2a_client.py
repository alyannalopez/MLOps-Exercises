#!/usr/bin/env python3
"""
genie/a2a_client.py
JSON-RPC 2.0 client for OnIt's A2A server.

Tries 'SendMessage' (A2A v1.0 spec) first, then falls back to
'message/send' and 'tasks/send' (older SDK versions). Caches the
working method after the first successful call so subsequent requests
skip the probe.

Uses camelCase field names per the A2A spec:
  messageId, contextId, taskId (NOT message_id, context_id, task_id)

Reply extraction handles both A2A v1.0 and older response shapes:
  - Task-wrapper:  result.task.status.message.parts[*].text / artifacts / history
  - Task-type:     result.artifacts[*].parts[*].text
  - Message-type:  result.parts[*].text
  - Fallback:      result.history[*].parts[*].text (assistant / ROLE_AGENT)
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

import requests


log = logging.getLogger("a2a_client")


class OnItA2AClient:
    # Method candidates, tried in order. The first that returns a non-error
    # JSON-RPC response is cached in self._method for all subsequent calls.
    _METHODS = ("SendMessage", "message/send", "tasks/send")

    def __init__(
        self,
        host: str,
        port: int,
        rpc_path: str = "/",
        timeout_s: float = 120.0,
        agent_name: str = "OnIt",
    ) -> None:
        self.url = f"http://{host}:{port}{rpc_path or '/'}"
        self.timeout_s = timeout_s
        self.agent_name = agent_name
        self._method: Optional[str] = None  # cached after first success

    def send(self, text: str, context_id: str) -> str:
        """Send one user turn, return the agent's text reply."""
        # Try the cached method first, then probe all candidates.
        methods_to_try = (
            [self._method] if self._method else list(self._METHODS)
        )

        last_error: Optional[str] = None
        for method in methods_to_try:
            try:
                return self._try_send(method, text, context_id)
            except _MethodNotFound as e:
                last_error = str(e)
                log.debug("method %s not supported: %s", method, e)
                continue
            except _RpcError:
                raise  # re-raise real errors (invalid params, etc.)

        raise RuntimeError(
            f"No working A2A method found. Tried {self._METHODS}. "
            f"Last error: {last_error}"
        )

    def _try_send(self, method: str, text: str, context_id: str) -> str:
        """Build params for the given method, POST, return reply text.
        Raises _MethodNotFound if the server returns -32601.
        Raises _RpcError for other JSON-RPC errors."""
        message_id = str(uuid.uuid4())
        role = "ROLE_USER" if method == "SendMessage" else "user"
        parts = [{"text": text}] if method == "SendMessage" else [{"kind": "text", "text": text}]
        message = {
            "role": role,
            "messageId": message_id,        # camelCase, required by spec
            "contextId": context_id,        # camelCase
            "parts": parts,
        }

        if method in ("SendMessage", "message/send"):
            params = {"message": message}
        else:  # tasks/send (older SDK)
            params = {
                "id": str(uuid.uuid4()),     # task ID
                "sessionId": context_id,     # camelCase
                "message": message,
            }

        body = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": method,
            "params": params,
        }
        headers = {"A2A-Version": "1.0"} if method == "SendMessage" else {}
        log.debug("POST %s method=%s text=%r", self.url, method, text[:120])
        r = requests.post(self.url, json=body, headers=headers, timeout=self.timeout_s)
        r.raise_for_status()
        resp = r.json()

        if "error" in resp:
            err = resp["error"]
            code = err.get("code", 0)
            msg = err.get("message", "")
            if code == -32601:
                raise _MethodNotFound(f"{method}: {msg}")
            raise _RpcError(f"A2A JSON-RPC error {code}: {msg}")

        result = resp.get("result") or {}
        reply = self._extract_text(result)
        # Cache the working method for next time
        if self._method is None:
            self._method = method
            log.info("A2A method locked: %s", method)
        log.debug("A2A reply (%s): %r", method, reply[:120])
        return reply

    def fetch_agent_card(self) -> dict:
        """GET /.well-known/agent-card.json - mostly for boot-time logging."""
        url = self.url.rstrip("/") + "/.well-known/agent-card.json"
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _extract_text(result: dict) -> str:
        texts: list[str] = []
        task = result.get("task") if isinstance(result.get("task"), dict) else None
        sources = [task, result] if task else [result]

        for src in sources:
            # A2A v1.0 task status message: status.message.parts[*].text
            status_msg = ((src.get("status") or {}).get("message")) or {}
            for part in status_msg.get("parts") or []:
                if part.get("kind") == "text" or "text" in part:
                    t = part.get("text") or ""
                    if t:
                        texts.append(t)
            if texts:
                return "\n".join(texts).strip()

            # Primary: artifacts[*].parts[*].text (task-type response)
            for art in src.get("artifacts") or []:
                for part in art.get("parts") or []:
                    if part.get("kind") == "text" or "text" in part:
                        t = part.get("text") or ""
                        if t:
                            texts.append(t)
            if texts:
                return "\n".join(texts).strip()

            # Alternative: parts[*].text (message-type response)
            for part in src.get("parts") or []:
                if part.get("kind") == "text" or "text" in part:
                    t = part.get("text") or ""
                    if t:
                        texts.append(t)
            if texts:
                return "\n".join(texts).strip()

            # Fallback: history[*].parts[*].text (assistant / ROLE_AGENT role only)
            for msg in reversed(src.get("history") or []):
                if msg.get("role") in ("assistant", "ROLE_AGENT"):
                    for part in msg.get("parts") or []:
                        if part.get("kind") == "text" or "text" in part:
                            t = part.get("text") or ""
                            if t:
                                texts.append(t)
                    if texts:
                        return "\n".join(texts).strip()

        return ""


# --- internal exceptions for control flow ---
class _MethodNotFound(Exception):
    """JSON-RPC -32601: the server doesn't have this method registered."""


class _RpcError(Exception):
    """Any other JSON-RPC error (invalid params, internal error, etc.)."""
