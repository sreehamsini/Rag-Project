import logging
import sys

class RAGLogger:
    """
    Standardized logger for the RAG project.
    Provides structured logging to both console and file.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGLogger, cls).__new__(cls)
            cls._instance._setup_logger()
        return cls._instance

    def _setup_logger(self):
        self.logger = logging.getLogger("RAGProject")
        self.logger.setLevel(logging.DEBUG)

        # Formatter
        formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%H:%M:%S'
        )

        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

    def info(self, msg):
        self.logger.info(msg)

    def debug(self, msg):
        self.logger.debug(msg)

    def warning(self, msg):
        self.logger.warning(msg)

    def error(self, msg):
        self.logger.error(msg)

    def exception(self, msg):
        """Log an error together with the active exception traceback."""
        self.logger.exception(msg)

    def critical(self, msg):
        self.logger.critical(msg)

# Global logger instance
logger = RAGLogger()
