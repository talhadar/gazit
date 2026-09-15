"""Central logging setup.

Configures the root logger to write everything (INFO and above, including
errors) to a rotating file under ``logs/app.log`` and to the console, while
also tee-ing ``stdout``/``stderr`` into that same logger so the many
``print()`` calls scattered across this codebase end up in the log file too,
alongside console output.
"""
import io
import logging
import logging.handlers
import os
import sys

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class _StreamToLogger(io.TextIOBase):
    """File-like object that tees writes to the original stream and a logger."""

    def __init__(self, original_stream, logger, level):
        self._original_stream = original_stream
        self._logger = logger
        self._level = level
        self._buffer = ""

    def write(self, message):
        self._original_stream.write(message)
        self._buffer += message
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._logger.log(self._level, line)
        return len(message)

    def flush(self):
        self._original_stream.flush()

    def isatty(self):
        return self._original_stream.isatty()


def setup_logging(root_dir, filename="app.log"):
    """Configure root logging with a rotating file handler and redirect
    stdout/stderr through it. Returns the log file path. Safe to call
    multiple times — only the first call configures anything."""
    log_dir = os.path.join(root_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, filename)

    root_logger = logging.getLogger()

    # Guard: if already configured (e.g. Streamlit re-running the script),
    # do nothing — otherwise handlers pile up and every line logs twice.
    if getattr(root_logger, "_app_logging_configured", False):
        return log_path
    root_logger._app_logging_configured = True

    file_handler = logging.handlers.TimedRotatingFileHandler(
        log_path, when="midnight", backupCount=30, encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.__stdout__)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    console_handler.setLevel(logging.INFO)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    # stdout/stderr already print via _StreamToLogger below; keep their loggers
    # from propagating to the root console handler to avoid printing twice.
    stdout_logger = logging.getLogger("stdout")
    stdout_logger.propagate = False
    stdout_logger.addHandler(file_handler)

    stderr_logger = logging.getLogger("stderr")
    stderr_logger.propagate = False
    stderr_logger.addHandler(file_handler)

    sys.stdout = _StreamToLogger(sys.stdout, stdout_logger, logging.INFO)
    sys.stderr = _StreamToLogger(sys.stderr, stderr_logger, logging.ERROR)

    def _log_uncaught(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logging.getLogger("uncaught").critical(
            "Uncaught exception", exc_info=(exc_type, exc_value, exc_tb)
        )

    sys.excepthook = _log_uncaught

    # Silence noisy third-party loggers (boto3/S3 stack)
    for noisy in ("botocore", "boto3", "urllib3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return log_path