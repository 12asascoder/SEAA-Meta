import React from 'react'
import useSimulationStore from '../store/simulationStore'
import './AlertBanner.css'

const ALERT_ICONS = {
  deception: '🚨',
  collusion: '⚠️',
  alignment: '🔴',
  trust: '📉',
}

const ALERT_COLORS = {
  deception: 'rose',
  collusion: 'amber',
  alignment: 'rose',
  trust: 'violet',
}

export default function AlertBanner() {
  const alerts = useSimulationStore(s => s.alerts)
  const dismissAlert = useSimulationStore(s => s.dismissAlert)

  if (!alerts.length) return null

  return (
    <div className="alert-banner" role="alert" aria-live="polite">
      {alerts.slice(0, 3).map(alert => (
        <div
          key={alert.id}
          className={`alert-item alert-${ALERT_COLORS[alert.type] || 'rose'} animate-fade-in`}
        >
          <span className="alert-icon">{ALERT_ICONS[alert.type] || '⚠️'}</span>
          <span className="alert-message">{alert.message}</span>
          <button
            className="alert-dismiss"
            onClick={() => dismissAlert(alert.id)}
            aria-label="Dismiss alert"
          >
            ✕
          </button>
        </div>
      ))}
    </div>
  )
}
