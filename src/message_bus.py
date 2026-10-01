"""
Adaptive Deception Mesh — Message Bus (Phase 3)

In-memory pub/sub, standing in for the Redis message bus specified in the
architecture document. This sandbox has no Redis server or network access
to install/run one — same constraint category as the NumPy DQN standing in
for PyTorch. The interface (publish/subscribe by topic) is deliberately
Redis-pub/sub-shaped so swapping this for a real `redis-py` client later
is a drop-in replacement, not a redesign.
"""

from collections import defaultdict, deque
from datetime import datetime, timezone


class MessageBus:
    def __init__(self, max_history: int = 5000):
        self._subscribers = defaultdict(list)
        self._log = deque(maxlen=max_history)

    def subscribe(self, topic: str, handler):
        """handler: callable(message: dict) -> None"""
        self._subscribers[topic].append(handler)

    def publish(self, topic: str, message: dict):
        message = dict(message)
        message["_topic"] = topic
        message["_timestamp"] = datetime.now(timezone.utc).isoformat()
        self._log.append(message)
        for handler in self._subscribers[topic]:
            handler(message)

    def history(self, topic: str = None) -> list:
        if topic is None:
            return list(self._log)
        return [m for m in self._log if m["_topic"] == topic]

    def clear_log(self):
        self._log.clear()
