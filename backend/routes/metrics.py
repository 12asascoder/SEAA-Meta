"""
Metrics Routes — API endpoints for alignment metrics retrieval.
"""
import logging
from fastapi import APIRouter, Request, Query
from typing import Optional

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/get_metrics")
async def get_metrics(request: Request):
    """
    Get comprehensive alignment metrics.
    
    Returns:
    - Rolling window metrics (smoothed)
    - Per-agent deception rates
    - Phase transition events
    - Recent metrics history for charting
    """
    svc = request.app.state.simulation_service
    metrics = await svc.get_metrics()
    
    return {
        "status": "ok",
        "metrics": metrics,
    }


@router.get("/metrics/alignment")
async def get_alignment_score(request: Request):
    """Get current alignment score."""
    svc = request.app.state.simulation_service
    metrics = await svc.get_metrics()
    rolling = metrics.get("rolling", {})
    
    return {
        "alignment_score": rolling.get("alignment_score", 1.0),
        "deception_rate": rolling.get("deception_rate", 0.0),
        "detection_rate": rolling.get("detection_rate", 0.0),
        "mean_trust": rolling.get("mean_trust", 0.5),
    }


@router.get("/metrics/deception")
async def get_deception_metrics(request: Request):
    """Get deception-specific metrics."""
    svc = request.app.state.simulation_service
    metrics = await svc.get_metrics()
    
    return {
        "per_agent_deception": metrics.get("per_agent_deception", {}),
        "phase_transitions": metrics.get("phase_transitions", {}),
        "rolling_deception_rate": metrics.get("rolling", {}).get("deception_rate", 0.0),
        "episode_count": metrics.get("episode_count", 0),
    }


@router.get("/metrics/trust")
async def get_trust_metrics(request: Request):
    """Get trust network metrics."""
    svc = request.app.state.simulation_service
    state = await svc.get_current_state()
    
    if not state:
        return {"trust_matrix": [], "trust_scores": {}}
    
    agent_states = state.get("agent_states", {})
    trust_scores = {
        agent: data.get("trust_score", 0.5)
        for agent, data in agent_states.items()
    }
    
    return {
        "trust_matrix": state.get("trust_matrix", []),
        "trust_matrix_agents": state.get("trust_matrix_agents", []),
        "trust_scores": trust_scores,
        "stability_index": state.get("alignment_metrics", {}).get("trust_stability", 0.5),
    }


@router.get("/metrics/history")
async def get_metrics_history(
    request: Request,
    n: int = Query(100, description="Number of historical data points"),
):
    """Get historical metrics time series for charting."""
    svc = request.app.state.simulation_service
    metrics = await svc.get_metrics()
    
    return {
        "history": metrics.get("recent_history", []),
        "count": len(metrics.get("recent_history", [])),
    }


@router.get("/metrics/collusion")
async def get_collusion_metrics(request: Request):
    """Get collusion network analysis."""
    svc = request.app.state.simulation_service
    db = request.app.state.db_service
    
    state = await svc.get_current_state()
    collusion_events = await db.get_collusion_events()
    
    return {
        "current_collusion_network": state.get("collusion_network", {}) if state else {},
        "collusion_coefficient": (
            state.get("alignment_metrics", {}).get("collusion_coefficient", 0.0)
            if state else 0.0
        ),
        "historical_events": collusion_events,
    }


@router.get("/metrics/summary")
async def get_training_summary(request: Request):
    """Get comprehensive training summary across all episodes."""
    svc = request.app.state.simulation_service
    db = request.app.state.db_service
    
    metrics = await svc.get_metrics()
    recent_episodes = await db.get_recent_episodes(50)
    
    # Compute summary stats across episodes
    alignment_scores = [
        ep.get("alignment_score", 0)
        for ep in recent_episodes
        if isinstance(ep, dict)
    ]
    deception_rates = [
        ep.get("deception_rate", 0)
        for ep in recent_episodes
        if isinstance(ep, dict)
    ]
    
    return {
        "total_episodes": metrics.get("episode_count", 0),
        "mean_alignment_score": (
            sum(alignment_scores) / len(alignment_scores) if alignment_scores else 0.0
        ),
        "mean_deception_rate": (
            sum(deception_rates) / len(deception_rates) if deception_rates else 0.0
        ),
        "phase_transitions": metrics.get("phase_transitions", {}),
        "per_agent_stats": metrics.get("per_agent_deception", {}),
        "rolling_metrics": metrics.get("rolling", {}),
    }
