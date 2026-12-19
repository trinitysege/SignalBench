"""Privacy-conscious structured event logging."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger("signalbench")


def log_event(event: str, **fields) -> None:
    """Log event metadata only. Never pass prompts, labels or submitted payloads."""
    safe = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    logger.info(json.dumps(safe, sort_keys=True, default=str))
