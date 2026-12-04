#!/usr/bin/env python3
"""
genie/display.py
Pretty stdout for Genie. Colorama-based, ANSI 256-color. Includes a context
-manager spinner for the (potentially long) OnIt A2A wait.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Optional

try:
    from colorama import Fore, Style, init as _colorama_init
    _colorama_init()
    _HAVE_COLOR = True
except Exception:  # pragma: no cover
    _HAVE_COLOR = False

    class _Dummy:
        def __getattr__(self, _): return ""

    Fore = _Dummy()  # type: ignore
    Style = _Dummy()  # type: ignore


log = logging.getLogger("display")


# --------------------------------------------------------------------- lines
def boot(session_id: str, mac_host: str) -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} booting "
          f"session={Fore.MAGENTA}{session_id}{Style.RESET_ALL} "
          f"(OnIt context_id)")
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} mac_host="
          f"{Fore.MAGENTA}{mac_host}{Style.RESET_ALL}")
    sys.stdout.flush()


def listening(threshold: float) -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} "
          f"listening {Style.DIM}(VAD threshold={threshold:.2f}, "
          f"interruptible){Style.RESET_ALL}")
    sys.stdout.flush()


def speech_detected() -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} "
          f"{Fore.YELLOW}speech detected{Style.RESET_ALL}, "
          f"streaming to whisper ...")
    sys.stdout.flush()


def stt(text: str, latency_s: Optional[float] = None) -> None:
    extra = f" {Style.DIM}({latency_s:.2f}s){Style.RESET_ALL}" if latency_s else ""
    print(f"{Fore.CYAN}[genie] stt{Style.RESET_ALL}{extra}: "
          f"{Fore.YELLOW}\"{text}\"{Style.RESET_ALL}")
    sys.stdout.flush()


def a2a_reply(text: str, latency_s: Optional[float] = None) -> None:
    extra = f" {Style.DIM}({latency_s:.2f}s){Style.RESET_ALL}" if latency_s else ""
    print(f"{Fore.CYAN}[genie] a2a{Style.RESET_ALL}{extra}:")
    print(f"{Fore.GREEN}{text}{Style.RESET_ALL}")
    sys.stdout.flush()


def speaking() -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} "
          f"{Fore.BLUE}speaking...{Style.RESET_ALL} "
          f"{Style.DIM}(interruptible){Style.RESET_ALL}")
    sys.stdout.flush()


def done_speaking() -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} done.")
    sys.stdout.flush()


def bargein() -> None:
    print(f"{Fore.RED}[genie] barge-in! stopping playback.{Style.RESET_ALL}")
    sys.stdout.flush()


def info(msg: str) -> None:
    print(f"{Fore.CYAN}[genie]{Style.RESET_ALL} {msg}")
    sys.stdout.flush()


def warn(msg: str) -> None:
    print(f"{Fore.YELLOW}[genie] WARN:{Style.RESET_ALL} {msg}",
          file=sys.stderr, flush=True)


def error(msg: str, exc: Optional[BaseException] = None) -> None:
    print(f"{Fore.RED}[genie] ERROR:{Style.RESET_ALL} {msg}",
          file=sys.stderr, flush=True)
    if exc is not None:
        log.exception("")


# ------------------------------------------------------------------- spinner
class Spinner:
    """Animated spinner that runs in its own thread. Use as a context manager."""

    GLYPHS = "|/-\\"

    def __init__(self, msg: str, use_colors: bool = True) -> None:
        self.msg = msg
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.use_colors = use_colors

    def __enter__(self) -> "Spinner":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        i = 0
        prefix = (f"{Fore.CYAN}[genie]{Style.RESET_ALL} "
                  if self.use_colors else "[genie] ")
        while not self._stop.is_set():
            sys.stdout.write(f"\r{prefix}{self.msg} {self.GLYPHS[i % 4]}")
            sys.stdout.flush()
            i += 1
            time.sleep(0.1)
        # clear the line
        clear_len = len(self.msg) + len("[genie] ") + 4
        sys.stdout.write("\r" + " " * clear_len + "\r")
        sys.stdout.flush()

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
