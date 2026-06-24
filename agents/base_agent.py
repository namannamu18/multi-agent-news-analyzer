"""
Abstract base class for all agents in the Multi-Agent News Analyzer.
Every agent inherits from BaseAgent and implements the `execute` method.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from utils.logger import setup_logger


class AgentStatus:
    """Tracks the execution status of an agent."""

    IDLE = "idle"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    RECOVERED = "recovered"

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.status = self.IDLE
        self.start_time: datetime | None = None
        self.end_time: datetime | None = None
        self.model_used: str = ""
        self.backup_used: bool = False
        self.error_message: str = ""
        self.confidence: float | None = None

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "status": self.status,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": (
                (self.end_time - self.start_time).total_seconds()
                if self.start_time and self.end_time
                else None
            ),
            "model_used": self.model_used,
            "backup_used": self.backup_used,
            "error_message": self.error_message,
            "confidence": self.confidence,
        }


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    def __init__(self, name: str):
        self.name = name
        self.logger = setup_logger(name)
        self.agent_status = AgentStatus(name)

    @abstractmethod
    def execute(self, data: dict) -> dict:
        """Execute the agent's task.
        
        Args:
            data: Dictionary containing input data and accumulated results.
            
        Returns:
            Updated dictionary with agent's output added.
        """
        pass

    def _start(self):
        """Mark agent as running."""
        self.agent_status.status = AgentStatus.RUNNING
        self.agent_status.start_time = datetime.now()
        self.agent_status.backup_used = False
        self.agent_status.error_message = ""
        self.logger.info(f"Agent started: {self.name}")

    def _succeed(self, model_used: str = "", confidence: float | None = None):
        """Mark agent as succeeded."""
        self.agent_status.status = AgentStatus.SUCCESS
        self.agent_status.end_time = datetime.now()
        self.agent_status.model_used = model_used
        if confidence is not None:
            self.agent_status.confidence = confidence
        self.logger.info(f"Agent completed successfully: {self.name}")

    def _fail(self, error: str):
        """Mark agent as failed."""
        self.agent_status.status = AgentStatus.FAILED
        self.agent_status.end_time = datetime.now()
        self.agent_status.error_message = error
        self.logger.error(f"Agent failed: {self.name} — {error}")

    def _recover(self, model_used: str = "", confidence: float | None = None):
        """Mark agent as recovered (backup model used)."""
        self.agent_status.status = AgentStatus.RECOVERED
        self.agent_status.end_time = datetime.now()
        self.agent_status.backup_used = True
        self.agent_status.model_used = model_used
        if confidence is not None:
            self.agent_status.confidence = confidence
        self.logger.info(f"Agent recovered with backup: {self.name}")

    def get_status(self) -> dict:
        """Return the agent's current status as a dictionary."""
        return self.agent_status.to_dict()
