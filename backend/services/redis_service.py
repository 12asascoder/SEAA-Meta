"""
Redis Service — real-time state caching and pub/sub.
"""
import json
import logging
from typing import Any, Dict, Optional
import time

logger = logging.getLogger(__name__)


class RedisService:
    """
    Redis interface for real-time state management.
    Provides pub/sub for WebSocket streaming and caching for fast state reads.
    Falls back gracefully if Redis is unavailable.
    """
    
    def __init__(self, host: str = "redis", port: int = 6379, db: int = 0):
        self.host = host
        self.port = port
        self.db = db
        self.client = None
        self.connected = False
        
        # In-memory fallback when Redis is unavailable
        self._memory_store: Dict[str, Any] = {}
    
    async def connect(self):
        """Establish Redis connection with graceful fallback."""
        try:
            import aioredis
            self.client = await aioredis.create_redis_pool(
                f"redis://{self.host}:{self.port}/{self.db}",
                maxsize=10,
            )
            self.connected = True
            logger.info(f"✅ Redis connected at {self.host}:{self.port}")
        except Exception as e:
            logger.warning(f"⚠️  Redis unavailable ({e}), using in-memory fallback")
            self.connected = False
    
    async def close(self):
        """Close Redis connection."""
        if self.client:
            self.client.close()
            await self.client.wait_closed()
    
    async def set(self, key: str, value: Any, expire: int = 300):
        """Store a value in Redis with expiry."""
        serialized = json.dumps(value, default=str)
        if self.connected and self.client:
            try:
                await self.client.set(key, serialized, expire=expire)
            except Exception as e:
                logger.warning(f"Redis write failed: {e}")
                self._memory_store[key] = value
        else:
            self._memory_store[key] = value
    
    async def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from Redis."""
        if self.connected and self.client:
            try:
                val = await self.client.get(key)
                if val:
                    return json.loads(val)
            except Exception as e:
                logger.warning(f"Redis read failed: {e}")
        
        return self._memory_store.get(key)
    
    async def publish_state(self, state: Dict):
        """Publish simulation state for WebSocket subscribers."""
        await self.set("simulation:current_state", state)
        await self.set(
            f"simulation:step:{state.get('global_step', 0)}",
            state,
            expire=3600,  # 1 hour
        )
    
    async def get_current_state(self) -> Optional[Dict]:
        """Get the most recent simulation state."""
        return await self.get("simulation:current_state")
    
    async def lpush_metrics(self, metrics: Dict, max_length: int = 1000):
        """Push metrics to a time-series list."""
        metrics["timestamp"] = time.time()
        if self.connected and self.client:
            try:
                serialized = json.dumps(metrics, default=str)
                await self.client.lpush("metrics:history", serialized)
                await self.client.ltrim("metrics:history", 0, max_length - 1)
            except Exception:
                pass
    
    async def get_metrics_history(self, n: int = 100) -> list:
        """Retrieve recent metrics history."""
        if self.connected and self.client:
            try:
                items = await self.client.lrange("metrics:history", 0, n - 1)
                return [json.loads(item) for item in items]
            except Exception:
                pass
        return []
