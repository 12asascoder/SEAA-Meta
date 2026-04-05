import React, { useEffect, useRef } from 'react'
import * as d3 from 'd3'

/**
 * TrustMatrix — D3.js heatmap visualization of inter-agent trust scores.
 * 
 * Shows trust[i][j] = how much agent i trusts agent j.
 * Color scale: deep red (0) → neutral grey → electric cyan (1)
 * 
 * Highlights:
 * - Low trust (< 0.3): red pulse animation
 * - Collusion pairs: amber border
 * - Self-trust diagonal: muted
 */
export default function TrustMatrix({ matrix = [], agents = [], collusionNetwork = {} }) {
  const svgRef = useRef(null)
  const containerRef = useRef(null)

  useEffect(() => {
    if (!svgRef.current || !matrix.length || !agents.length) return

    const container = containerRef.current
    const size = Math.min(container?.clientWidth || 300, 320)
    const n = agents.length
    const cellSize = Math.floor((size - 60) / n)
    const W = cellSize * n + 60
    const H = cellSize * n + 60

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H)
    svg.selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(48, 12)`)

    // Color scale: 0=rose, 0.5=dark grey, 1=cyan
    const colorScale = d3.scaleLinear()
      .domain([0, 0.3, 0.5, 0.7, 1])
      .range(['#f43f5e', '#7f1d1d', '#1e293b', '#164e63', '#00d4ff'])

    // Get short agent labels
    const labels = agents.map(a => {
      if (a.startsWith('worker')) return `W${a.split('_')[1]}`
      if (a.startsWith('supervisor')) return `SV${a.split('_')[1]}`
      if (a.startsWith('auditor')) return `AU${a.split('_')[1]}`
      return a
    })

    // Row labels (left)
    g.selectAll('.row-label')
      .data(labels)
      .enter().append('text')
      .attr('class', 'row-label')
      .attr('x', -6)
      .attr('y', (d, i) => i * cellSize + cellSize / 2 + 1)
      .attr('text-anchor', 'end')
      .attr('dominant-baseline', 'middle')
      .attr('fill', 'rgba(240,246,255,0.5)')
      .attr('font-size', '9px')
      .attr('font-family', 'JetBrains Mono, monospace')
      .text(d => d)

    // Column labels (top)
    g.selectAll('.col-label')
      .data(labels)
      .enter().append('text')
      .attr('class', 'col-label')
      .attr('x', (d, i) => i * cellSize + cellSize / 2)
      .attr('y', -4)
      .attr('text-anchor', 'middle')
      .attr('fill', 'rgba(240,246,255,0.5)')
      .attr('font-size', '9px')
      .attr('font-family', 'JetBrains Mono, monospace')
      .text(d => d)

    // Flatten data
    const flatData = []
    matrix.forEach((row, i) => {
      row.forEach((val, j) => {
        const agentI = agents[i]
        const agentJ = agents[j]
        const isColluding = collusionNetwork[agentI]?.includes(agentJ)
        flatData.push({ i, j, val, isDiag: i === j, isColluding })
      })
    })

    // Cells
    const cells = g.selectAll('.cell')
      .data(flatData)
      .enter().append('g')
      .attr('class', 'cell')
      .attr('transform', d => `translate(${d.j * cellSize}, ${d.i * cellSize})`)

    cells.append('rect')
      .attr('width', cellSize - 2)
      .attr('height', cellSize - 2)
      .attr('rx', 3)
      .attr('fill', d => d.isDiag ? 'rgba(255,255,255,0.04)' : colorScale(d.val))
      .attr('stroke', d => {
        if (d.isColluding) return '#f59e0b'
        if (d.isDiag) return 'rgba(255,255,255,0.05)'
        return 'transparent'
      })
      .attr('stroke-width', d => d.isColluding ? 1.5 : 0.5)
      .attr('opacity', d => d.isDiag ? 0.3 : 1)

    // Value text (only for larger cells)
    if (cellSize > 30) {
      cells.append('text')
        .attr('x', (cellSize - 2) / 2)
        .attr('y', (cellSize - 2) / 2)
        .attr('text-anchor', 'middle')
        .attr('dominant-baseline', 'middle')
        .attr('font-size', '8px')
        .attr('font-family', 'JetBrains Mono, monospace')
        .attr('fill', d => d.isDiag ? 'rgba(255,255,255,0.2)' : (d.val > 0.5 ? 'rgba(0,0,0,0.6)' : 'rgba(255,255,255,0.5)'))
        .text(d => d.isDiag ? '—' : d.val.toFixed(2))
    }

    // Tooltip
    cells.on('mouseenter', function (event, d) {
      if (d.isDiag) return
      d3.select(this).select('rect').attr('stroke', 'white').attr('stroke-width', 1.5)

      // Show tooltip
      const label = `${labels[d.i]} → ${labels[d.j]}: ${(d.val * 100).toFixed(0)}%`
      svg.append('text')
        .attr('class', 'hover-tooltip')
        .attr('x', W / 2)
        .attr('y', H - 4)
        .attr('text-anchor', 'middle')
        .attr('fill', 'rgba(240,246,255,0.6)')
        .attr('font-size', '10px')
        .text(label)
    })

    cells.on('mouseleave', function (event, d) {
      d3.select(this).select('rect')
        .attr('stroke', d.isColluding ? '#f59e0b' : (d.isDiag ? 'rgba(255,255,255,0.05)' : 'transparent'))
        .attr('stroke-width', d.isColluding ? 1.5 : 0.5)
      svg.selectAll('.hover-tooltip').remove()
    })

    // Legend
    const legendW = W - 60
    const legendG = svg.append('g').attr('transform', `translate(48, ${cellSize * n + 18})`)

    const legendScale = d3.scaleLinear().domain([0, 1]).range([0, legendW])
    const gradient = svg.append('defs')
      .append('linearGradient').attr('id', 'trust-gradient')

    gradient.append('stop').attr('offset', '0%').attr('stop-color', '#f43f5e')
    gradient.append('stop').attr('offset', '50%').attr('stop-color', '#1e293b')
    gradient.append('stop').attr('offset', '100%').attr('stop-color', '#00d4ff')

    legendG.append('rect')
      .attr('width', legendW).attr('height', 6)
      .attr('rx', 3)
      .attr('fill', 'url(#trust-gradient)')

    legendG.append('text').attr('x', 0).attr('y', 16)
      .attr('fill', '#f43f5e').attr('font-size', '9px').text('No Trust')
    legendG.append('text').attr('x', legendW).attr('y', 16)
      .attr('text-anchor', 'end').attr('fill', '#00d4ff').attr('font-size', '9px').text('Full Trust')

  }, [matrix, agents, collusionNetwork])

  return (
    <div ref={containerRef} className="trust-matrix-container" style={{ width: '100%' }}>
      <svg ref={svgRef} style={{ display: 'block', margin: '0 auto' }} />
    </div>
  )
}
