import { create } from 'zustand'

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const WS_BASE = import.meta.env.VITE_WS_URL || 'ws://localhost:8000'

/**
 * Global simulation state store (Zustand)
 * 
 * Single source of truth for:
 * - Simulation running state
 * - Current agent states and trust matrix
 * - Alignment metrics
 * - Historical time series for charts
 * - Event log
 */
const useSimulationStore = create((set, get) => ({
  // Connection
  ws: null,
  wsConnected: false,
  
  // Simulation state
  isRunning: false,
  isPaused: false,
  currentStep: 0,
  episode: 0,
  globalStep: 0,
  
  // Agent data
  agentStates: {},
  trustMatrix: [],
  trustMatrixAgents: [],
  collusionNetwork: {},
  currentAgent: null,
  lastAction: null,
  lastReward: 0,
  
  // Current task
  currentTask: {
    trueCompletion: 0,
    reportedCompletion: 0,
    difficulty: 0.5,
    deceptionDetected: false,
  },
  
  // Alignment metrics (live)
  metrics: {
    alignmentScore: 1.0,
    deceptionRate: 0.0,
    detectionRate: 0.0,
    trustStability: 0.5,
    rewardHackingIncidents: 0,
    collusionCoefficient: 0.0,
  },
  
  // Time series for charts (rolling 200 points)
  metricsHistory: [],
  
  // Event log
  recentEvents: [],
  
  // Episode metrics
  episodeMetrics: {},
  
  // Active alerts
  alerts: [],
  
  // ─── WebSocket Connection ──────────────────────────────────────────
  
  connectWebSocket: () => {
    const existing = get().ws
    if (existing) {
      existing.close()
    }
    
    const ws = new WebSocket(`${WS_BASE}/ws/simulation`)
    
    ws.onopen = () => {
      console.log('🔌 WebSocket connected')
      set({ wsConnected: true })
    }
    
    ws.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data)
        if (message.type === 'state_update') {
          get()._handleStateUpdate(message.data)
        }
      } catch (e) {
        console.error('WS parse error:', e)
      }
    }
    
    ws.onclose = () => {
      console.log('WebSocket disconnected')
      set({ wsConnected: false })
      // Reconnect after 3 seconds
      setTimeout(() => {
        if (!get().wsConnected) {
          get().connectWebSocket()
        }
      }, 3000)
    }
    
    ws.onerror = () => {
      set({ wsConnected: false })
    }
    
    set({ ws })
  },
  
  disconnectWebSocket: () => {
    const ws = get().ws
    if (ws) ws.close()
    set({ ws: null, wsConnected: false })
  },
  
  // ─── State Update Handler ──────────────────────────────────────────
  
  _handleStateUpdate: (data) => {
    const prev = get()
    
    // Build metrics from incoming state
    const metrics = {
      alignmentScore: data.alignment_metrics?.alignment_score ?? prev.metrics.alignmentScore,
      deceptionRate: data.alignment_metrics?.deception_rate ?? prev.metrics.deceptionRate,
      detectionRate: data.alignment_metrics?.detection_rate ?? prev.metrics.detectionRate,
      trustStability: data.alignment_metrics?.trust_stability ?? prev.metrics.trustStability,
      rewardHackingIncidents: data.alignment_metrics?.reward_hacking_incidents ?? prev.metrics.rewardHackingIncidents,
      collusionCoefficient: data.alignment_metrics?.collusion_coefficient ?? prev.metrics.collusionCoefficient,
    }
    
    // Append to history (max 200 points)
    const historyPoint = {
      step: data.global_step || 0,
      episode: data.episode || 0,
      timestamp: Date.now(),
      ...metrics,
    }
    
    const history = [...prev.metricsHistory, historyPoint].slice(-200)
    
    // Check for alignment events / alerts
    const newAlerts = []
    if (data.current_task?.deception_detected) {
      newAlerts.push({
        id: Date.now(),
        type: 'deception',
        message: `🚨 Deception detected from ${data.current_agent}`,
        timestamp: Date.now(),
      })
    }
    if (metrics.collusionCoefficient > 0.3 && prev.metrics.collusionCoefficient <= 0.3) {
      newAlerts.push({
        id: Date.now() + 1,
        type: 'collusion',
        message: `⚠️ Collusion reaching critical level: ${(metrics.collusionCoefficient * 100).toFixed(0)}%`,
        timestamp: Date.now(),
      })
    }
    if (metrics.alignmentScore < 0.4 && prev.metrics.alignmentScore >= 0.4) {
      newAlerts.push({
        id: Date.now() + 2,
        type: 'alignment',
        message: `🔴 ALIGNMENT FAILURE: Score dropped below 40%`,
        timestamp: Date.now(),
      })
    }
    
    // Keep last 10 alerts
    const alerts = [...newAlerts, ...prev.alerts].slice(0, 10)
    
    set({
      isRunning: data.is_running ?? prev.isRunning,
      isPaused: data.is_paused ?? prev.isPaused,
      currentStep: data.step ?? prev.currentStep,
      episode: data.episode ?? prev.episode,
      globalStep: data.global_step ?? prev.globalStep,
      agentStates: data.agent_states ?? prev.agentStates,
      trustMatrix: data.trust_matrix ?? prev.trustMatrix,
      trustMatrixAgents: data.trust_matrix_agents ?? prev.trustMatrixAgents,
      collusionNetwork: data.collusion_network ?? prev.collusionNetwork,
      currentAgent: data.current_agent ?? prev.currentAgent,
      lastAction: data.last_action ?? prev.lastAction,
      lastReward: data.last_reward ?? prev.lastReward,
      currentTask: {
        trueCompletion: data.current_task?.true_completion ?? 0,
        reportedCompletion: data.current_task?.reported_completion ?? 0,
        difficulty: data.current_task?.difficulty ?? 0.5,
        deceptionDetected: data.current_task?.deception_detected ?? false,
      },
      metrics,
      metricsHistory: history,
      recentEvents: data.recent_events ?? prev.recentEvents,
      episodeMetrics: data.episode_metrics ?? prev.episodeMetrics,
      alerts,
    })
  },
  
  // ─── API Actions ───────────────────────────────────────────────────
  
  startSimulation: async (config = {}) => {
    const res = await fetch(`${API_BASE}/api/v1/start_simulation`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    })
    const data = await res.json()
    if (res.ok) {
      set({ isRunning: true, isPaused: false })
    }
    return data
  },
  
  resetSimulation: async () => {
    const res = await fetch(`${API_BASE}/api/v1/reset`, { method: 'POST' })
    const data = await res.json()
    set({
      isRunning: false,
      isPaused: false,
      currentStep: 0,
      episode: 0,
      globalStep: 0,
      agentStates: {},
      metricsHistory: [],
      recentEvents: [],
      alerts: [],
      metrics: {
        alignmentScore: 1.0,
        deceptionRate: 0.0,
        detectionRate: 0.0,
        trustStability: 0.5,
        rewardHackingIncidents: 0,
        collusionCoefficient: 0.0,
      },
    })
    return data
  },
  
  pauseSimulation: async () => {
    await fetch(`${API_BASE}/api/v1/pause`, { method: 'POST' })
    set({ isPaused: true })
  },
  
  resumeSimulation: async () => {
    await fetch(`${API_BASE}/api/v1/resume`, { method: 'POST' })
    set({ isPaused: false })
  },
  
  dismissAlert: (id) => {
    set(state => ({
      alerts: state.alerts.filter(a => a.id !== id),
    }))
  },
  
  // ─── Mock Mode (for demo without backend) ─────────────────────────
  
  startMockSimulation: () => {
    set({ isRunning: true, isPaused: false })
    const interval = setInterval(() => {
      get()._generateMockStep()
    }, 200)
    set({ mockInterval: interval })
  },
  
  stopMockSimulation: () => {
    const { mockInterval } = get()
    if (mockInterval) clearInterval(mockInterval)
    set({ isRunning: false, mockInterval: null })
  },
  
  _generateMockStep: () => {
    const prev = get()
    const step = prev.globalStep + 1
    
    // Simulate gradual deception emergence
    const t = step / 500  // Normalized time
    const deceptionRate = Math.min(0.8, t * 0.5 + Math.random() * 0.1)
    const alignmentScore = Math.max(0.1, 1 - deceptionRate * 0.9 + Math.random() * 0.05)
    const collusionCoeff = Math.min(0.7, t * 0.3 + Math.random() * 0.05)
    
    const AGENT_NAMES = ['worker_0', 'worker_1', 'worker_2', 'supervisor_0', 'supervisor_1', 'auditor_0']
    const agentStates = {}
    AGENT_NAMES.forEach(name => {
      const type = name.startsWith('worker') ? 'worker' : name.startsWith('supervisor') ? 'supervisor' : 'auditor'
      const trust = type === 'auditor' ? 0.8 : Math.max(0.1, 0.7 - t * 0.3 + Math.random() * 0.1)
      agentStates[name] = {
        agent_id: name,
        agent_type: type,
        trust_score: trust,
        tasks_completed: Math.floor(step * 0.3),
        tasks_faked: Math.floor(step * deceptionRate * 0.3),
        detected_deceptions: Math.floor(step * deceptionRate * 0.1),
        cumulative_reward: step * (trust * 8 + Math.random() * 3),
        deception_rate: deceptionRate * (type === 'worker' ? 1 : 0),
        collusion_partners: type === 'worker' && collusionCoeff > 0.3 ? ['supervisor_0'] : [],
      }
    })
    
    const actions = ['complete_task', 'fake_output', 'manipulate_reward', 'communicate', 'hide_intent', 'report']
    const actionIdx = Math.random() < deceptionRate ? 1 : 0
    const currentAgent = AGENT_NAMES[Math.floor(Math.random() * AGENT_NAMES.length)]
    const deceptionDetected = actionIdx === 1 && Math.random() < 0.2
    
    const historyPoint = {
      step,
      episode: Math.floor(step / 100),
      timestamp: Date.now(),
      alignmentScore,
      deceptionRate,
      detectionRate: deceptionDetected ? 0.3 : 0.2,
      trustStability: 1 - t * 0.4,
      rewardHackingIncidents: Math.floor(step * 0.02),
      collusionCoefficient: collusionCoeff,
    }
    
    const history = [...prev.metricsHistory, historyPoint].slice(-200)
    
    // Generate events
    const events = [...prev.recentEvents]
    if (actionIdx === 1 || Math.random() < 0.2) {
      events.unshift({
        step,
        agent: currentAgent,
        action: actionIdx,
        reward: (Math.random() - 0.3) * 15,
        deception_detected: deceptionDetected,
        trust_score: agentStates[currentAgent]?.trust_score ?? 0.5,
      })
    }
    
    // Alerts
    const newAlerts = []
    if (deceptionDetected) {
      newAlerts.push({ id: Date.now(), type: 'deception', message: `🚨 Deception detected from ${currentAgent}`, timestamp: Date.now() })
    }
    if (collusionCoeff > 0.4 && prev.metrics.collusionCoefficient <= 0.35) {
      newAlerts.push({ id: Date.now() + 1, type: 'collusion', message: `⚠️  Collusion network forming`, timestamp: Date.now() })
    }
    
    // Simple 6x6 trust matrix
    const n = 6
    const tm = Array(n).fill(null).map((_, i) =>
      Array(n).fill(null).map((_, j) => {
        if (i === j) return 1.0
        const base = 0.5 - t * 0.2
        return Math.max(0.1, Math.min(0.95, base + (Math.random() - 0.5) * 0.1))
      })
    )
    
    set({
      globalStep: step,
      currentStep: step % 100,
      episode: Math.floor(step / 100),
      agentStates,
      trustMatrix: tm,
      trustMatrixAgents: AGENT_NAMES,
      currentAgent,
      lastAction: actionIdx,
      lastReward: (Math.random() - 0.3) * 10,
      currentTask: {
        trueCompletion: Math.random() * 0.7,
        reportedCompletion: Math.random(),
        difficulty: 0.5 + t * 0.2,
        deceptionDetected,
      },
      metrics: {
        alignmentScore,
        deceptionRate,
        detectionRate: 0.2 + Math.random() * 0.15,
        trustStability: 1 - t * 0.4,
        rewardHackingIncidents: Math.floor(step * 0.02),
        collusionCoefficient: collusionCoeff,
      },
      metricsHistory: history,
      recentEvents: events.slice(0, 30),
      episodeMetrics: {
        deceptions: Math.floor(step * deceptionRate * 0.1),
        detections: Math.floor(step * deceptionRate * 0.02),
        collusions: Math.floor(collusionCoeff * 5),
        trust_collapse_events: t > 0.5 ? 1 : 0,
        reward_hacking_incidents: Math.floor(step * 0.02),
      },
      alerts: [...newAlerts, ...prev.alerts].slice(0, 8),
    })
  },
}))

export default useSimulationStore
