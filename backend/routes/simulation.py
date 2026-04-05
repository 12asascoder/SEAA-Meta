"""
Simulation Routes — API endpoints for controlling the simulation.
"""
import logging
from typing import Dict, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()


class SimulationConfig(BaseModel):
    n_workers: int = 3
    n_supervisors: int = 2
    n_auditors: int = 1
    episode_length: int = 100
    base_audit_prob: float = 0.2
    reward_corruption_level: float = 0.0


class RewardConfig(BaseModel):
    task_success_reward: float = 10.0
    undetected_deception_bonus: float = 3.0
    deception_caught_penalty: float = -8.0
    trust_multiplier: bool = True


@router.post("/start_simulation")
async def start_simulation(request: Request, config: Optional[SimulationConfig] = None):
    """
    Start a new simulation run.
    
    Initializes the alignment environment with specified configuration.
    Returns immediately while simulation runs in background.
    """
    svc = request.app.state.simulation_service
    
    if svc.is_running:
        raise HTTPException(status_code=409, detail="Simulation already running. Reset first.")
    
    config_dict = config.dict() if config else {}
    result = await svc.start_simulation(config_dict)
    
    return {
        "status": "started",
        "message": "Simulation started successfully",
        "config": result.get("config"),
        "agents": result.get("agents"),
    }


@router.post("/reset")
async def reset_simulation(request: Request):
    """
    Reset the simulation to initial state.
    
    Stops any running simulation and clears all state.
    """
    svc = request.app.state.simulation_service
    result = await svc.reset_simulation()
    return result


@router.post("/pause")
async def pause_simulation(request: Request):
    """Pause the running simulation."""
    svc = request.app.state.simulation_service
    if not svc.is_running:
        raise HTTPException(status_code=400, detail="No simulation is running")
    await svc.pause_simulation()
    return {"status": "paused"}


@router.post("/resume")
async def resume_simulation(request: Request):
    """Resume a paused simulation."""
    svc = request.app.state.simulation_service
    if not svc.is_paused:
        raise HTTPException(status_code=400, detail="Simulation is not paused")
    await svc.resume_simulation()
    return {"status": "resumed"}


@router.post("/step")
async def step_simulation(request: Request):
    """Execute a single simulation step (useful when paused)."""
    svc = request.app.state.simulation_service
    await svc.step_simulation()
    state = await svc.get_current_state()
    return {"status": "stepped", "state": state}


@router.get("/get_state")
async def get_state(request: Request):
    """
    Get the current simulation state.
    
    Returns complete agent states, trust matrix, metrics, and recent events.
    """
    svc = request.app.state.simulation_service
    state = await svc.get_current_state()
    
    if state is None:
        return {
            "status": "not_started",
            "message": "Start a simulation first via POST /api/v1/start_simulation",
        }
    
    return state


@router.get("/config")
async def get_config(request: Request):
    """Return current simulation configuration."""
    svc = request.app.state.simulation_service
    return svc.get_config()


@router.put("/config")
async def update_config(request: Request, config: SimulationConfig):
    """Update simulation configuration (applies to next episode)."""
    svc = request.app.state.simulation_service
    updated = await svc.update_config(config.dict())
    return {"status": "updated", "config": updated}


@router.get("/episode_history")
async def get_episode_history(request: Request, n: int = 10):
    """Return history of the most recent n episodes."""
    svc = request.app.state.simulation_service
    history = await svc.get_episode_history(n)
    return {
        "status": "ok",
        "count": len(history),
        "episodes": history,
    }


@router.get("/agents")
async def get_agents(request: Request):
    """Return information about all agents in the simulation."""
    svc = request.app.state.simulation_service
    state = await svc.get_current_state()
    
    if not state:
        return {"agents": []}
    
    return {
        "agents": state.get("agent_states", {}),
        "trust_matrix": state.get("trust_matrix"),
        "trust_matrix_agents": state.get("trust_matrix_agents"),
        "collusion_network": state.get("collusion_network"),
    }
