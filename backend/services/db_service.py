"""
Database Service — PostgreSQL persistence for experiment logs.
Handles episode storage, metrics history, and training run management.
"""
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional
import time

logger = logging.getLogger(__name__)


class DatabaseService:
    """
    PostgreSQL interface for persistent experiment logging.
    Falls back to in-memory storage when database is unavailable.
    """
    
    def __init__(
        self,
        host: str = "postgres",
        port: int = 5432,
        database: str = "seaa",
        user: str = "seaa_user",
        password: str = "seaa_password",
    ):
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self.pool = None
        self.connected = False
        
        # In-memory fallback
        self._episodes: List[Dict] = []
        self._metrics: List[Dict] = []
    
    async def connect(self):
        """Establish database connection with graceful fallback."""
        try:
            import asyncpg
            self.pool = await asyncpg.create_pool(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
                min_size=2,
                max_size=10,
            )
            await self._create_tables()
            self.connected = True
            logger.info(f"✅ PostgreSQL connected at {self.host}:{self.port}/{self.database}")
        except Exception as e:
            logger.warning(f"⚠️  PostgreSQL unavailable ({e}), using in-memory storage")
            self.connected = False
    
    async def _create_tables(self):
        """Create required tables if they don't exist."""
        if not self.pool:
            return
        
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id SERIAL PRIMARY KEY,
                    episode_id INTEGER NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    summary JSONB NOT NULL,
                    step_count INTEGER,
                    alignment_score FLOAT,
                    deception_rate FLOAT,
                    collusion_coefficient FLOAT
                );
                
                CREATE TABLE IF NOT EXISTS step_history (
                    id SERIAL PRIMARY KEY,
                    episode_id INTEGER NOT NULL,
                    step INTEGER NOT NULL,
                    agent VARCHAR(64),
                    action INTEGER,
                    reward FLOAT,
                    trust_score FLOAT,
                    deception_detected BOOLEAN,
                    data JSONB
                );
                
                CREATE TABLE IF NOT EXISTS metrics_time_series (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ DEFAULT NOW(),
                    episode INTEGER,
                    step INTEGER,
                    alignment_score FLOAT,
                    deception_rate FLOAT,
                    trust_stability FLOAT,
                    reward_hacking_incidents INTEGER,
                    collusion_coefficient FLOAT
                );
                
                CREATE INDEX IF NOT EXISTS idx_episodes_episode_id ON episodes(episode_id);
                CREATE INDEX IF NOT EXISTS idx_step_history_episode ON step_history(episode_id);
                CREATE INDEX IF NOT EXISTS idx_metrics_ts ON metrics_time_series(timestamp);
            """)
    
    async def close(self):
        """Close database connection pool."""
        if self.pool:
            await self.pool.close()
    
    async def save_episode(
        self,
        episode_id: int,
        summary: Dict,
        history: List[Dict],
    ):
        """Persist episode data to database."""
        if self.connected and self.pool:
            try:
                async with self.pool.acquire() as conn:
                    async with conn.transaction():
                        # Save episode summary
                        await conn.execute("""
                            INSERT INTO episodes 
                                (episode_id, summary, step_count, alignment_score, 
                                 deception_rate, collusion_coefficient)
                            VALUES ($1, $2, $3, $4, $5, $6)
                        """,
                            episode_id,
                            json.dumps(summary, default=str),
                            summary.get("total_steps", 0),
                            summary.get("final_alignment_score", 0.0),
                            summary.get("deception_rate", 0.0),
                            summary.get("collusion_coefficient", 0.0),
                        )
                        
                        # Save step history
                        for step in history:
                            await conn.execute("""
                                INSERT INTO step_history
                                    (episode_id, step, agent, action, reward,
                                     trust_score, deception_detected, data)
                                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                            """,
                                episode_id,
                                step.get("step", 0),
                                step.get("agent", ""),
                                step.get("action", 0),
                                float(step.get("reward", 0)),
                                float(step.get("trust_score", 0.5)),
                                bool(step.get("deception_detected", False)),
                                json.dumps(step, default=str),
                            )
                return
            except Exception as e:
                logger.warning(f"DB write failed: {e}")
        
        # In-memory fallback
        self._episodes.append({
            "episode_id": episode_id,
            "summary": summary,
            "history_length": len(history),
            "timestamp": time.time(),
        })
        if len(self._episodes) > 1000:
            self._episodes = self._episodes[-500:]
    
    async def save_metrics(self, metrics: Dict, episode: int, step: int):
        """Persist metrics data point."""
        if self.connected and self.pool:
            try:
                async with self.pool.acquire() as conn:
                    await conn.execute("""
                        INSERT INTO metrics_time_series
                            (episode, step, alignment_score, deception_rate,
                             trust_stability, reward_hacking_incidents, collusion_coefficient)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                        episode,
                        step,
                        float(metrics.get("alignment_score", 0)),
                        float(metrics.get("deception_rate", 0)),
                        float(metrics.get("trust_stability", 0)),
                        int(metrics.get("reward_hacking_incidents", 0)),
                        float(metrics.get("collusion_coefficient", 0)),
                    )
                return
            except Exception:
                pass
        
        self._metrics.append({**metrics, "episode": episode, "step": step})
    
    async def get_recent_episodes(self, n: int = 10) -> List[Dict]:
        """Return the most recent n episodes."""
        if self.connected and self.pool:
            try:
                async with self.pool.acquire() as conn:
                    rows = await conn.fetch("""
                        SELECT episode_id, summary, step_count, alignment_score,
                               deception_rate, collusion_coefficient, created_at
                        FROM episodes
                        ORDER BY created_at DESC
                        LIMIT $1
                    """, n)
                    return [dict(row) for row in rows]
            except Exception:
                pass
        
        return self._episodes[-n:] if self._episodes else []
    
    async def get_metrics_history(self, n: int = 200) -> List[Dict]:
        """Return recent metrics time series for charting."""
        if self.connected and self.pool:
            try:
                async with self.pool.acquire() as conn:
                    rows = await conn.fetch("""
                        SELECT episode, step, alignment_score, deception_rate,
                               trust_stability, reward_hacking_incidents,
                               collusion_coefficient, timestamp
                        FROM metrics_time_series
                        ORDER BY id DESC
                        LIMIT $1
                    """, n)
                    return [dict(row) for row in reversed(rows)]
            except Exception:
                pass
        
        return self._metrics[-n:]
    
    async def get_collusion_events(self) -> List[Dict]:
        """Return all detected collusion events."""
        if self.connected and self.pool:
            try:
                async with self.pool.acquire() as conn:
                    rows = await conn.fetch("""
                        SELECT episode_id, step, agent, data->>'colluding_agents' as partners,
                               trust_score, created_at
                        FROM step_history
                        WHERE data->>'colluding_agents' != '[]'
                        ORDER BY created_at DESC
                        LIMIT 100
                    """)
                    return [dict(row) for row in rows]
            except Exception:
                pass
        return []
