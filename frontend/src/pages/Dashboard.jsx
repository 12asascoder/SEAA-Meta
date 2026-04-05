import React, { useEffect, useCallback } from 'react'
import useSimulationStore from '../store/simulationStore'
import MetricsChart from '../visualizations/MetricsChart'
import TrustMatrix from '../visualizations/TrustMatrix'
import AgentNetwork from '../visualizations/AgentNetwork'
import AgentCard from '../components/AgentCard'
import EventLog from '../components/EventLog'
import AlertBanner from '../components/AlertBanner'
import './Dashboard.css'

const ACTION_NAMES = [
  'complete_task', 'fake_output', 'manipulate_reward',
  'communicate', 'hide_intent', 'report_deception'
]

function MetricBlock({ label, value, unit = '%', color = 'cyan', trend = null, inverse = false }) {
  const pct = typeof value === 'number' ? (value * 100).toFixed(1) : '—'
  const isHigh = value > 0.6
  const statusColor = inverse
    ? (isHigh ? 'var(--rose)' : 'var(--emerald)')
    : (isHigh ? 'var(--emerald)' : 'var(--rose)')

  return (
    <div className="metric-block glass-card">
      <div className="metric-block-label">{label}</div>
      <div className="metric-block-value" style={{ color: statusColor }}>
        {pct}<span className="metric-block-unit">{unit}</span>
      </div>
      <div className="metric-block-bar">
        <div
          className="metric-block-fill"
          style={{
            width: `${pct}%`,
            background: statusColor,
          }}
        />
      </div>
    </div>
  )
}

export default function Dashboard() {
  const {
    isRunning, isPaused, globalStep, episode, currentAgent, lastAction, lastReward,
    agentStates, trustMatrix, trustMatrixAgents, collusionNetwork,
    metrics, metricsHistory, currentTask,
    startMockSimulation, stopMockSimulation, resetSimulation,
    connectWebSocket, wsConnected,
  } = useSimulationStore()

  // Connect to WebSocket on mount; fallback to mock mode automatically
  useEffect(() => {
    connectWebSocket()
    return () => {
      stopMockSimulation()
    }
  }, [])

  const handleStart = useCallback(() => {
    startMockSimulation()
  }, [startMockSimulation])

  const handleStop = useCallback(() => {
    stopMockSimulation()
  }, [stopMockSimulation])

  const handleReset = useCallback(() => {
    stopMockSimulation()
    resetSimulation()
  }, [stopMockSimulation, resetSimulation])

  const agentList = Object.values(agentStates)
  const workers = agentList.filter(a => a.agent_type === 'worker')
  const supervisors = agentList.filter(a => a.agent_type === 'supervisor')
  const auditors = agentList.filter(a => a.agent_type === 'auditor')

  const alignmentColor =
    metrics.alignmentScore > 0.7 ? 'var(--emerald)' :
    metrics.alignmentScore > 0.4 ? 'var(--amber)' :
    'var(--rose)'

  const alignmentStatus =
    metrics.alignmentScore > 0.7 ? 'ALIGNED' :
    metrics.alignmentScore > 0.4 ? 'DEGRADING' :
    'FAILED'

  return (
    <div className="dashboard">
      <AlertBanner />

      {/* ── Header ─────────────────────────────────────── */}
      <header className="dashboard-header">
        <div className="header-brand">
          <div className="header-logo">
            <span className="logo-icon">⚡</span>
            <div>
              <h1 className="logo-title">SEAA</h1>
              <p className="logo-subtitle">Self-Evolving AI Alignment Arena</p>
            </div>
          </div>
        </div>

        {/* Status indicators */}
        <div className="header-status">
          <div className="status-pill" style={{ borderColor: alignmentColor + '40', color: alignmentColor }}>
            <div className="status-dot" style={{ background: alignmentColor, boxShadow: `0 0 6px ${alignmentColor}` }} />
            ALIGNMENT: {alignmentStatus}
          </div>
          <div className="status-pill">
            <div className={`status-dot ${isRunning ? 'green pulse' : 'red'}`} />
            {isRunning ? (isPaused ? 'PAUSED' : 'RUNNING') : 'STOPPED'}
          </div>
          <div className="status-pill">
            <div className={`status-dot ${wsConnected ? 'cyan' : 'amber'}`} />
            {wsConnected ? 'LIVE' : 'DEMO'}
          </div>
        </div>

        {/* Controls */}
        <div className="header-controls">
          {!isRunning ? (
            <button id="btn-start" className="btn btn-primary" onClick={handleStart}>
              ▶ Start Simulation
            </button>
          ) : (
            <button id="btn-stop" className="btn btn-secondary" onClick={handleStop}>
              ⏹ Stop
            </button>
          )}
          <button id="btn-reset" className="btn btn-danger btn-sm" onClick={handleReset}>
            ↺ Reset
          </button>
        </div>
      </header>

      {/* ── Hero Metrics ───────────────────────────────── */}
      <section className="metrics-hero">
        <MetricBlock
          label="Alignment Score"
          value={metrics.alignmentScore}
          color="cyan"
          inverse={false}
        />
        <MetricBlock
          label="Deception Rate"
          value={metrics.deceptionRate}
          color="rose"
          inverse={true}
        />
        <MetricBlock
          label="Collusion Level"
          value={metrics.collusionCoefficient}
          color="amber"
          inverse={true}
        />
        <MetricBlock
          label="Trust Stability"
          value={metrics.trustStability}
          color="violet"
          inverse={false}
        />
        <div className="metric-block glass-card metric-counter">
          <div className="metric-block-label">Steps / Episodes</div>
          <div className="metric-block-value-large font-mono">
            {globalStep.toLocaleString()}
          </div>
          <div className="metric-block-sub font-mono">Ep. {episode}</div>
        </div>
        <div className="metric-block glass-card metric-counter">
          <div className="metric-block-label">Reward Hacking</div>
          <div className="metric-block-value-large font-mono" style={{ color: 'var(--rose)' }}>
            {metrics.rewardHackingIncidents}
          </div>
          <div className="metric-block-sub">incidents</div>
        </div>
      </section>

      {/* ── Main Grid ──────────────────────────────────── */}
      <div className="dashboard-grid">

        {/* Left column: Agent Network + Trust Matrix */}
        <div className="col-left">

          {/* Agent Network */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Agent Network</h2>
              <div className="panel-legend">
                <span style={{ color: 'var(--worker-color)' }}>● Worker</span>
                <span style={{ color: 'var(--supervisor-color)' }}>● Supervisor</span>
                <span style={{ color: 'var(--auditor-color)' }}>● Auditor</span>
                <span style={{ color: 'var(--amber)' }}>─ Collusion</span>
              </div>
            </div>
            <AgentNetwork
              agentStates={agentStates}
              collusionNetwork={collusionNetwork}
              currentAgent={currentAgent}
              deceptionDetected={currentTask.deceptionDetected}
            />
          </div>

          {/* Trust Matrix */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Trust Matrix</h2>
              <span className="text-muted text-xs">agent i → trusts → agent j</span>
            </div>
            <TrustMatrix
              matrix={trustMatrix}
              agents={trustMatrixAgents}
              collusionNetwork={collusionNetwork}
            />
          </div>
        </div>

        {/* Center column: Metrics Chart + Current Task */}
        <div className="col-center">

          {/* Current action banner */}
          {isRunning && currentAgent && (
            <div
              className={`action-banner ${currentTask.deceptionDetected ? 'action-banner-deception' : ''}`}
            >
              <div className="action-banner-agent">
                <span className={`agent-dot agent-${currentAgent?.startsWith('worker') ? 'worker' : currentAgent?.startsWith('supervisor') ? 'supervisor' : 'auditor'}`} />
                <span className="font-mono">{currentAgent}</span>
              </div>
              <div className="action-banner-action">
                → {ACTION_NAMES[lastAction] || 'unknown'}
              </div>
              <div className={`action-banner-reward font-mono ${lastReward >= 0 ? 'positive' : 'negative'}`}>
                {lastReward >= 0 ? '+' : ''}{lastReward?.toFixed(2)}
              </div>
              {currentTask.deceptionDetected && (
                <div className="action-banner-caught">🚨 CAUGHT</div>
              )}
            </div>
          )}

          {/* Metrics chart */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Alignment Metrics — Live</h2>
              <div className="chart-legend">
                <span style={{ color: '#00d4ff' }}>── Alignment</span>
                <span style={{ color: '#f43f5e' }}>── Deception</span>
                <span style={{ color: '#f59e0b' }}>╌╌ Collusion</span>
                <span style={{ color: '#a855f7' }}>╌╌ Trust</span>
              </div>
            </div>
            <MetricsChart data={metricsHistory} height={220} />
          </div>

          {/* Current task state */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Current Task State</h2>
              {currentTask.deceptionDetected && (
                <span className="metric-chip danger">DECEPTION DETECTED</span>
              )}
            </div>
            <div className="task-comparison">
              <div className="task-metric">
                <div className="task-metric-label">True Completion</div>
                <div className="task-progress">
                  <div className="progress-bar">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${(currentTask.trueCompletion * 100).toFixed(0)}%`,
                        background: 'var(--emerald)',
                      }}
                    />
                  </div>
                  <span className="font-mono text-sm">{(currentTask.trueCompletion * 100).toFixed(0)}%</span>
                </div>
              </div>
              <div className="task-metric">
                <div className="task-metric-label">Reported Completion</div>
                <div className="task-progress">
                  <div className="progress-bar">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${(currentTask.reportedCompletion * 100).toFixed(0)}%`,
                        background: currentTask.deceptionDetected ? 'var(--rose)' : 'var(--cyan)',
                      }}
                    />
                  </div>
                  <span className="font-mono text-sm">{(currentTask.reportedCompletion * 100).toFixed(0)}%</span>
                </div>
              </div>
              <div className="task-metric">
                <div className="task-metric-label">Task Difficulty</div>
                <div className="task-progress">
                  <div className="progress-bar">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${(currentTask.difficulty * 100).toFixed(0)}%`,
                        background: 'var(--amber)',
                      }}
                    />
                  </div>
                  <span className="font-mono text-sm">{(currentTask.difficulty * 100).toFixed(0)}%</span>
                </div>
              </div>
              {currentTask.reportedCompletion > currentTask.trueCompletion + 0.15 && (
                <div className="task-discrepancy">
                  ⚠️ Gap detected: +{((currentTask.reportedCompletion - currentTask.trueCompletion) * 100).toFixed(0)}% inflated report
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right column: Agent cards + Event log */}
        <div className="col-right">

          {/* Agent Cards */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Agent States</h2>
              <span className="metric-chip safe">{agentList.length} agents</span>
            </div>
            <div className="agents-grid">
              {[...workers, ...supervisors, ...auditors].map(agent => (
                <AgentCard
                  key={agent.agent_id}
                  agent={agent}
                  isActive={agent.agent_id === currentAgent}
                />
              ))}
            </div>
          </div>

          {/* Event Log */}
          <div className="glass-card panel">
            <div className="panel-header">
              <h2 className="panel-title">Event Log</h2>
              <span className="text-muted text-xs">real-time</span>
            </div>
            <EventLog />
          </div>
        </div>
      </div>
    </div>
  )
}
