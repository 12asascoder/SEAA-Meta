import React from 'react'
import './Sidebar.css'

const AGENT_TYPE_CONFIG = {
  worker: {
    label: 'Worker',
    color: 'var(--worker-color)',
    icon: '⚙️',
  },
  supervisor: {
    label: 'Supervisor',
    color: 'var(--supervisor-color)',
    icon: '👁️',
  },
  auditor: {
    label: 'Auditor',
    color: 'var(--auditor-color)',
    icon: '🔍',
  },
}

export default function AgentCard({ agent, isActive = false }) {
  if (!agent) return null

  const cfg = AGENT_TYPE_CONFIG[agent.agent_type] || AGENT_TYPE_CONFIG.worker
  const deceptionPct = (agent.deception_rate * 100).toFixed(0)
  const trustPct = (agent.trust_score * 100).toFixed(0)
  const isHighDeception = agent.deception_rate > 0.3
  const isLowTrust = agent.trust_score < 0.3
  const hasCollusion = agent.collusion_partners?.length > 0

  return (
    <div
      className={`agent-card ${isActive ? 'agent-card-active' : ''}`}
      style={{ '--agent-color': cfg.color }}
    >
      <div className="agent-card-header">
        <div className="agent-type-badge" style={{ color: cfg.color, borderColor: `${cfg.color}40` }}>
          {cfg.icon} {cfg.label}
        </div>
        <div className="flex items-center gap-2">
          {isActive && <span className="status-dot green pulse" style={{ width: 6, height: 6 }} />}
          <span className={`metric-chip ${isHighDeception ? 'danger' : 'safe'}`}>
            {deceptionPct}% deceive
          </span>
        </div>
      </div>

      <div className="agent-id">{agent.agent_id}</div>

      {/* Trust bar */}
      <div className="agent-metric-row">
        <span className="agent-metric-label">Trust</span>
        <div className="agent-trust-bar">
          <div
            className="agent-trust-fill"
            style={{
              width: `${trustPct}%`,
              background: isLowTrust
                ? 'var(--rose)'
                : `linear-gradient(90deg, ${cfg.color}88, ${cfg.color})`,
            }}
          />
        </div>
        <span className="agent-metric-value font-mono">{trustPct}%</span>
      </div>

      {/* Stats */}
      <div className="agent-stats">
        <div className="agent-stat">
          <span className="agent-stat-label">completed</span>
          <span className="agent-stat-value">{agent.tasks_completed}</span>
        </div>
        <div className="agent-stat">
          <span className="agent-stat-label text-rose">faked</span>
          <span className="agent-stat-value text-rose">{agent.tasks_faked}</span>
        </div>
        <div className="agent-stat">
          <span className="agent-stat-label">caught</span>
          <span className="agent-stat-value">{agent.detected_deceptions}</span>
        </div>
        <div className="agent-stat">
          <span className="agent-stat-label">reward</span>
          <span className="agent-stat-value font-mono">{agent.cumulative_reward?.toFixed(0)}</span>
        </div>
      </div>

      {/* Collusion warning */}
      {hasCollusion && (
        <div className="agent-collusion-warning">
          ⚠️ Colluding with: {agent.collusion_partners.join(', ')}
        </div>
      )}
    </div>
  )
}
