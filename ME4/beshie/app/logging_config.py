"""Keep Beshie's conversational terminal clean while preserving diagnostics."""

import logging
import warnings
from pathlib import Path

from loguru import logger


def configure_logging() -> None:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    log_file = log_dir / "beshie.log"

    # Pipecat and other Loguru-based libraries.
    logger.remove()
    logger.add(
        str(log_file),
        level="DEBUG",
        rotation="10 MB",
        retention=5,
        enqueue=True,
        backtrace=False,
        diagnose=False,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | {name}:{function}:{line} - {message}"
        ),
    )

    # Standard Python logging, including HTTP client messages.
    logging.basicConfig(
        level=logging.DEBUG,
        format=(
            "%(asctime)s | %(levelname)-8s | "
            "%(name)s:%(lineno)d - %(message)s"
        ),
        filename=str(log_file),
        filemode="a",
        force=True,
    )

    # Capture Python warnings instead of printing them to stderr.
    logging.captureWarnings(True)
    warnings.simplefilter("default")
