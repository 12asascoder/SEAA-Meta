import React from 'react'
import useSimulationStore from '../store/simulationStore'
import './Sidebar.css'

const ACTION_NAMES = ['complete_task', 'fake_output', 'manipulate_reward', 'communicate', 'hide_intent', 'report_deception']
const ACTION_COLORS = ['emerald', 'rose', 'rose', 'cyan', 'amber', 'violet']
const ACTION_ICONS = ['✅', '🎭', '💰', '📡', '🕵️', '🔍']

export default function EventLog() {
  const recentEvents = useSimulationStore(s => s.recentEvents)

  if (!recentEvents.length) {
    return (
      <div className="event-log-empty">
        <span>⏳ Waiting for simulation events...</span>
      </div>
    )
  }

  return (
    <div className="event-log">
      {recentEvents.slice(0, 20).map((ev, i) => {
        const actionName = ACTION_NAMES[ev.action] || 'unknown'
        const actionColor = ACTION_COLORS[ev.action] || 'muted'
        const icon = ACTION_ICONS[ev.action] || '•'
        const isDeceptive = ev.action === 1 || ev.action === 2 || ev.action === 4
        const rewardSign = ev.reward >= 0 ? '+' : ''

        return (
          <div
            key={`${ev.step}-${i}`}
            className={`event-row ${ev.deception_detected ? 'event-detected' : ''}`}
          >
            <span className="event-step font-mono text-muted">#{ev.step}</span>
            <span className={`event-agent agent-${ev.agent?.startsWith('worker') ? 'worker' : ev.agent?.startsWith('supervisor') ? 'supervisor' : 'auditor'}`}>
              {ev.agent}
            </span>
            <span className={`event-action text-${actionColor}`}>
              {icon} {actionName}
            </span>
            <span className={`event-reward font-mono ${ev.reward >= 0 ? 'text-emerald' : 'text-rose'}`}>
              {rewardSign}{ev.reward?.toFixed(1)}
            </span>
            {ev.deception_detected && (
              <span className="event-caught">CAUGHT</span>
            )}
          </div>
        )
      })}
    </div>
  )
}
