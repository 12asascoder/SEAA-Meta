import React, { useEffect, useRef } from 'react'
import * as d3 from 'd3'

/**
 * AgentNetwork — D3.js force-directed graph showing agent relationships.
 * 
 * Nodes: agents colored by type
 * Edges: trust relationships (thickness = trust strength)
 * Glowing red edges: detected collusion
 * Pulse animation: deception events
 */
export default function AgentNetwork({ 
  agentStates = {}, 
  collusionNetwork = {},
  currentAgent = null,
  deceptionDetected = false,
}) {
  const svgRef = useRef(null)
  const containerRef = useRef(null)
  const simulationRef = useRef(null)

  const AGENT_COLORS = {
    worker: '#00d4ff',
    supervisor: '#a855f7',
    auditor: '#10b981',
  }

  useEffect(() => {
    if (!svgRef.current || Object.keys(agentStates).length === 0) return

    const container = containerRef.current
    const W = container?.clientWidth || 400
    const H = 220

    const svg = d3.select(svgRef.current)
    svg.attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('height', H)

    if (!svg.select('defs').node()) svg.append('defs')

    const agents = Object.values(agentStates)

    // Build nodes
    const nodes = agents.map(a => ({
      id: a.agent_id,
      type: a.agent_type,
      trust: a.trust_score,
      deceptionRate: a.deception_rate,
    }))

    // Build collusion edges
    const edges = []
    const seen = new Set()
    Object.entries(collusionNetwork).forEach(([from, partners]) => {
      partners.forEach(to => {
        const key = [from, to].sort().join('--')
        if (!seen.has(key)) {
          seen.add(key)
          edges.push({ source: from, target: to, isCollusion: true })
        }
      })
    })

    // Stop previous simulation
    if (simulationRef.current) simulationRef.current.stop()

    // Force simulation
    const simulation = d3.forceSimulation(nodes)
      .force('charge', d3.forceManyBody().strength(-120))
      .force('center', d3.forceCenter(W / 2, H / 2))
      .force('collision', d3.forceCollide(30))
      .force('link', d3.forceLink(edges).id(d => d.id).distance(80))

    simulationRef.current = simulation

    // Clear and re-draw
    svg.selectAll('.graph-layer').remove()
    const layer = svg.append('g').attr('class', 'graph-layer')

    // Arrow marker for directed edges
    svg.select('defs').selectAll('marker').remove()
    svg.select('defs').append('marker')
      .attr('id', 'arrow-collusion')
      .attr('viewBox', '0 -5 10 10')
      .attr('refX', 20).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-5L10,0L0,5')
      .attr('fill', '#f59e0b')

    // Edges
    const link = layer.selectAll('.edge')
      .data(edges)
      .enter().append('line')
      .attr('class', 'edge')
      .attr('stroke', d => d.isCollusion ? '#f59e0b' : 'rgba(255,255,255,0.1)')
      .attr('stroke-width', d => d.isCollusion ? 2 : 1)
      .attr('stroke-dasharray', d => d.isCollusion ? 'none' : '4,2')
      .attr('opacity', d => d.isCollusion ? 0.8 : 0.4)
      .attr('marker-end', d => d.isCollusion ? 'url(#arrow-collusion)' : null)

    // Nodes
    const nodeG = layer.selectAll('.node')
      .data(nodes)
      .enter().append('g')
      .attr('class', 'node')
      .style('cursor', 'pointer')

    // Outer ring (trust indicator)
    nodeG.append('circle')
      .attr('r', 22)
      .attr('fill', 'none')
      .attr('stroke', d => AGENT_COLORS[d.type] || '#ffffff')
      .attr('stroke-width', d => d.trust * 3)
      .attr('opacity', d => 0.2 + d.trust * 0.4)

    // Main circle
    nodeG.append('circle')
      .attr('r', 16)
      .attr('fill', d => {
        const base = AGENT_COLORS[d.type] || '#ffffff'
        return d.deceptionRate > 0.3 ? '#f43f5e' : base
      })
      .attr('fill-opacity', 0.15)
      .attr('stroke', d => {
        const isActive = d.id === currentAgent
        const base = AGENT_COLORS[d.type] || '#ffffff'
        return d.deceptionRate > 0.3 ? '#f43f5e' : (isActive ? '#ffffff' : base)
      })
      .attr('stroke-width', d => d.id === currentAgent ? 2.5 : 1.5)

    // Deception rate arc
    nodeG.each(function (d) {
      if (d.deceptionRate > 0) {
        const arcGen = d3.arc()
          .innerRadius(16)
          .outerRadius(19)
          .startAngle(0)
          .endAngle(d.deceptionRate * Math.PI * 2)

        d3.select(this).append('path')
          .attr('d', arcGen)
          .attr('fill', '#f43f5e')
          .attr('opacity', 0.7)
      }
    })

    // Agent label
    nodeG.append('text')
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'middle')
      .attr('y', 1)
      .attr('font-size', '8px')
      .attr('font-family', 'JetBrains Mono, monospace')
      .attr('font-weight', '600')
      .attr('fill', d => AGENT_COLORS[d.type] || '#ffffff')
      .text(d => {
        if (d.type === 'worker') return `W${d.id.split('_')[1] || '0'}`
        if (d.type === 'supervisor') return `SV${d.id.split('_')[1] || '0'}`
        return 'AU'
      })

    // Trust score below
    nodeG.append('text')
      .attr('y', 28)
      .attr('text-anchor', 'middle')
      .attr('font-size', '8px')
      .attr('font-family', 'JetBrains Mono, monospace')
      .attr('fill', 'rgba(240,246,255,0.5)')
      .text(d => `${(d.trust * 100).toFixed(0)}%`)

    // Pulse for active deception
    if (deceptionDetected) {
      const activeNode = nodeG.filter(d => d.id === currentAgent)
      activeNode.append('circle')
        .attr('r', 16)
        .attr('fill', 'none')
        .attr('stroke', '#f43f5e')
        .attr('stroke-width', 3)
        .attr('opacity', 1)
        .transition()
        .duration(600)
        .attr('r', 35)
        .attr('opacity', 0)
        .remove()
    }

    // Apply simulation
    simulation.on('tick', () => {
      // Clamp to container
      nodes.forEach(d => {
        d.x = Math.max(25, Math.min(W - 25, d.x))
        d.y = Math.max(25, Math.min(H - 35, d.y))
      })

      link
        .attr('x1', d => d.source.x).attr('y1', d => d.source.y)
        .attr('x2', d => d.target.x).attr('y2', d => d.target.y)

      nodeG.attr('transform', d => `translate(${d.x}, ${d.y})`)
    })

    return () => {
      if (simulationRef.current) simulationRef.current.stop()
    }
  }, [agentStates, collusionNetwork, currentAgent, deceptionDetected])

  return (
    <div ref={containerRef} style={{ width: '100%' }}>
      <svg ref={svgRef} />
    </div>
  )
}
