"""
Agent 7: Monitor Agent
Core intelligence agent for system health monitoring.
Runs inline after each analysis agent (3-6), checks outputs, triggers backups.
Computes system health score and maintains recovery log.
"""

from agents.base_agent import BaseAgent
from utils.config import (
    CATEGORY_CONFIDENCE_THRESHOLD,
    SENTIMENT_CONFIDENCE_THRESHOLD,
    KEYWORD_MIN_COUNT,
    SUMMARY_MIN_WORDS,
    HEALTH_DEDUCTION_BACKUP_USED,
    HEALTH_DEDUCTION_AGENT_CRASH,
    HEALTH_DEDUCTION_LOW_CONFIDENCE,
)
from utils.logger import RecoveryLog


class MonitorAgent(BaseAgent):
    """Monitor system health, detect failures, and coordinate recovery."""

    def __init__(self):
        super().__init__("Monitor Agent")
        self.recovery_log = RecoveryLog()
        self._health_score = 100
        self._agents_using_backup = 0
        self._agents_crashed = 0
        self._low_confidence_results = 0

    def execute(self, data: dict) -> dict:
        """Compute final health score and compile monitoring results.
        
        Called after all analysis agents have run. Inspects their statuses
        and outputs to compute the system health score.
        
        Args:
            data: Pipeline data dict with all agent outputs and statuses.
            
        Returns:
            data with 'system_health', 'recovery_actions', 'recovery_log' added.
        """
        self._start()

        try:
            agent_statuses = data.get("agent_statuses", {})

            # Inspect each analysis agent's output
            self._check_category(data, agent_statuses)
            self._check_sentiment(data, agent_statuses)
            self._check_keywords(data, agent_statuses)
            self._check_summary(data, agent_statuses)

            # Also check processing agents
            self._check_processing(data, agent_statuses)

            # Compute health score
            self._compute_health_score()

            # Store results
            data["system_health"] = self._health_score
            data["recovery_actions"] = self.recovery_log.get_recovery_actions()
            data["recovery_log_entries"] = self.recovery_log.entries

            self._succeed(model_used="HealthMonitor")
            self.logger.info(f"System Health Score: {self._health_score}%")

        except Exception as e:
            self._fail(str(e))
            data["system_health"] = 0
            data["recovery_actions"] = []
            data["recovery_log_entries"] = []

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def wrap_agent_execution(self, agent, data: dict) -> dict:
        """Wrap an analysis agent's execution with monitoring.
        
        This method:
        1. Runs the agent
        2. Checks the output quality
        3. Logs any issues
        4. Returns the updated data
        """
        agent_name = agent.name
        self.recovery_log.info(f"Starting {agent_name}", agent=agent_name)

        try:
            data = agent.execute(data)
            status = data.get("agent_statuses", {}).get(agent_name, {})

            if status.get("status") == "recovered":
                self.recovery_log.action(
                    f"Switched to backup model: {status.get('model_used', 'unknown')}",
                    agent=agent_name,
                )
                self.recovery_log.success(
                    f"Recovery successful with {status.get('model_used', 'unknown')}",
                    agent=agent_name,
                )
            elif status.get("status") == "failed":
                self.recovery_log.error(
                    f"Agent failed: {status.get('error_message', 'unknown error')}",
                    agent=agent_name,
                )
            else:
                self.recovery_log.success(
                    f"Completed successfully with {status.get('model_used', 'unknown')}",
                    agent=agent_name,
                )

        except Exception as e:
            self.recovery_log.error(f"Agent crashed: {e}", agent=agent_name)
            self._agents_crashed += 1

            # Attempt restart
            self.recovery_log.action(f"Attempting restart of {agent_name}", agent=agent_name)
            try:
                data = agent.execute(data)
                self.recovery_log.success(f"Restart successful", agent=agent_name)
            except Exception as restart_error:
                self.recovery_log.error(
                    f"Restart failed: {restart_error}", agent=agent_name
                )

        return data

    def _check_processing(self, data: dict, agent_statuses: dict):
        """Check document processing and segmentation agents."""
        for agent_name in [
            "Document Processing Agent",
            "Article Segmentation Agent",
        ]:
            status = agent_statuses.get(agent_name, {})
            if status.get("status") == "failed":
                self._agents_crashed += 1
                self.recovery_log.warning(
                    f"Processing agent failed", agent=agent_name
                )

    def _check_category(self, data: dict, agent_statuses: dict):
        """Check category classification output."""
        agent_name = "Category Classification Agent"
        status = agent_statuses.get(agent_name, {})

        if status.get("status") == "failed":
            self._agents_crashed += 1
            return

        if status.get("backup_used"):
            self._agents_using_backup += 1

        confidence = data.get("category_confidence", 0)
        if confidence < CATEGORY_CONFIDENCE_THRESHOLD * 100:
            self._low_confidence_results += 1
            self.recovery_log.warning(
                f"Low confidence: {confidence:.1f}% (threshold: {CATEGORY_CONFIDENCE_THRESHOLD:.0%})",
                agent=agent_name,
            )

    def _check_sentiment(self, data: dict, agent_statuses: dict):
        """Check sentiment analysis output."""
        agent_name = "Sentiment Analysis Agent"
        status = agent_statuses.get(agent_name, {})

        if status.get("status") == "failed":
            self._agents_crashed += 1
            return

        if status.get("backup_used"):
            self._agents_using_backup += 1

        confidence = data.get("sentiment_confidence", 0)
        if confidence < SENTIMENT_CONFIDENCE_THRESHOLD * 100:
            self._low_confidence_results += 1
            self.recovery_log.warning(
                f"Low confidence: {confidence:.1f}% (threshold: {SENTIMENT_CONFIDENCE_THRESHOLD:.0%})",
                agent=agent_name,
            )

    def _check_keywords(self, data: dict, agent_statuses: dict):
        """Check keyword extraction output."""
        agent_name = "Keyword Extraction Agent"
        status = agent_statuses.get(agent_name, {})

        if status.get("status") == "failed":
            self._agents_crashed += 1
            return

        if status.get("backup_used"):
            self._agents_using_backup += 1

        keywords = data.get("keywords", [])
        if len(keywords) < KEYWORD_MIN_COUNT:
            self._low_confidence_results += 1
            self.recovery_log.warning(
                f"Only {len(keywords)} keywords extracted (minimum: {KEYWORD_MIN_COUNT})",
                agent=agent_name,
            )

    def _check_summary(self, data: dict, agent_statuses: dict):
        """Check summarization output."""
        agent_name = "Summarization Agent"
        status = agent_statuses.get(agent_name, {})

        if status.get("status") == "failed":
            self._agents_crashed += 1
            return

        if status.get("backup_used"):
            self._agents_using_backup += 1

        summary = data.get("summary", "")
        word_count = len(summary.split())
        if word_count < SUMMARY_MIN_WORDS:
            self._low_confidence_results += 1
            self.recovery_log.warning(
                f"Summary only {word_count} words (minimum: {SUMMARY_MIN_WORDS})",
                agent=agent_name,
            )

    def _compute_health_score(self):
        """Compute system health score using the specified formula.
        
        health_score = 100
        health_score -= 10  per agent that needed a backup model
        health_score -= 20  per agent that crashed and was restarted
        health_score -= 5   per low-confidence result
        health_score = max(0, health_score)
        """
        self._health_score = 100
        self._health_score -= self._agents_using_backup * HEALTH_DEDUCTION_BACKUP_USED
        self._health_score -= self._agents_crashed * HEALTH_DEDUCTION_AGENT_CRASH
        self._health_score -= self._low_confidence_results * HEALTH_DEDUCTION_LOW_CONFIDENCE
        self._health_score = max(0, self._health_score)

        self.recovery_log.info(
            f"Health Score: {self._health_score}% "
            f"(backups: {self._agents_using_backup}, "
            f"crashes: {self._agents_crashed}, "
            f"low-confidence: {self._low_confidence_results})",
            agent="Monitor Agent",
        )

    def reset(self):
        """Reset monitor state for a new analysis run."""
        self.recovery_log.clear()
        self._health_score = 100
        self._agents_using_backup = 0
        self._agents_crashed = 0
        self._low_confidence_results = 0
