import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Configures and returns a structured logger

    Using a standard logging to stdout ensures logs aren't swallowed in
    Docker containers (Fly.io) because it actively flushes out.
    """
    logger = logging.getLogger(name)

    # Only configure if not already configured
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        # Use stdout for standard info/debug messages
        handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


# Create a default core logger
logger = get_logger("traxly")
