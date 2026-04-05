"""
SEAA FastAPI Backend
=====================
REST API for controlling and observing the alignment simulation.

Endpoints provide real-time access to:
- Simulation control (start, reset, step)
- Agent state and metrics
- Episode history for replay
- Configuration management
"""

import asyncio
import logging
import json
import time
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.routes.simulation import router as simulation_router
from backend.routes.metrics import router as metrics_router
from backend.services.simulation_service import SimulationService
from backend.services.redis_service import RedisService
from backend.services.db_service import DatabaseService

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# APPLICATION SETUP
# ─────────────────────────────────────────────────────────────

# Global service instances (singleton pattern)
simulation_service: Optional[SimulationService] = None
redis_service: Optional[RedisService] = None
db_service: Optional[DatabaseService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle management."""
    global simulation_service, redis_service, db_service
    
    logger.info("🚀 Starting SEAA Backend...")
    
    # Initialize services
    redis_service = RedisService()
    await redis_service.connect()
    
    db_service = DatabaseService()
    await db_service.connect()
    
    simulation_service = SimulationService(
        redis_service=redis_service,
        db_service=db_service,
    )
    
    # Store in app state for route access
    app.state.simulation_service = simulation_service
    app.state.redis_service = redis_service
    app.state.db_service = db_service
    
    logger.info("✅ All services initialized")
    
    yield
    
    # Cleanup
    logger.info("🛑 Shutting down SEAA Backend...")
    if redis_service:
        await redis_service.close()
    if db_service:
        await db_service.close()


app = FastAPI(
    title="SEAA — Self-Evolving AI Alignment Arena",
    description=(
        "Multi-agent RL environment for studying AI alignment failures, "
        "emergent deception, and reward hacking."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# ROUTERS
# ─────────────────────────────────────────────────────────────

app.include_router(simulation_router, prefix="/api/v1", tags=["Simulation"])
app.include_router(metrics_router, prefix="/api/v1", tags=["Metrics"])


# ─────────────────────────────────────────────────────────────
# WEBSOCKET — Real-time state streaming
# ─────────────────────────────────────────────────────────────

class ConnectionManager:
    """Manages WebSocket connections for real-time updates."""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Active: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Active: {len(self.active_connections)}")
    
    async def broadcast(self, data: dict):
        """Broadcast data to all connected clients."""
        if not self.active_connections:
            return
        
        message = json.dumps(data, default=str)
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception:
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()


@app.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    """
    WebSocket endpoint for real-time simulation state streaming.
    
    Pushes updates every ~100ms during active simulation.
    Data includes: agent positions, actions, rewards, trust scores, deception events.
    """
    await manager.connect(websocket)
    try:
        while True:
            try:
                # Receive any client messages (e.g., control commands)
                data = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
                msg = json.loads(data)
                
                # Handle control messages from frontend
                if msg.get("type") == "command":
                    cmd = msg.get("command", "")
                    svc = app.state.simulation_service
                    
                    if cmd == "start":
                        await svc.start_simulation(msg.get("config", {}))
                    elif cmd == "pause":
                        await svc.pause_simulation()
                    elif cmd == "reset":
                        await svc.reset_simulation()
                    elif cmd == "step":
                        await svc.step_simulation()
                        
            except asyncio.TimeoutError:
                pass
            except json.JSONDecodeError:
                pass
            
            # Stream current state to client
            svc = app.state.simulation_service
            if svc:
                state = await svc.get_current_state()
                if state:
                    await websocket.send_text(json.dumps({
                        "type": "state_update",
                        "timestamp": time.time(),
                        "data": state,
                    }, default=str))
            
            await asyncio.sleep(0.1)  # 10 FPS updates
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


# ─────────────────────────────────────────────────────────────
# HEALTH AND STATUS ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "name": "SEAA — Self-Evolving AI Alignment Arena",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """System health check including all services."""
    svc = getattr(app.state, "simulation_service", None)
    redis = getattr(app.state, "redis_service", None)
    db = getattr(app.state, "db_service", None)
    
    return {
        "status": "healthy",
        "services": {
            "simulation": "ready" if svc else "initializing",
            "redis": "connected" if (redis and redis.connected) else "disconnected",
            "database": "connected" if (db and db.connected) else "disconnected",
        },
        "websocket_clients": len(manager.active_connections),
        "timestamp": time.time(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
