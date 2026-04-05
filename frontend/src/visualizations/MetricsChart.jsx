import React, { useEffect, useRef, useMemo } from 'react'
import * as d3 from 'd3'
import './MetricsChart.css'

/**
 * MetricsChart — D3.js time-series chart for alignment metrics.
 * 
 * Renders multiple overlaid lines:
 * - Alignment Score (cyan)
 * - Deception Rate (rose)
 * - Collusion Coefficient (amber)
 * - Trust Stability (violet)
 * 
 * Features:
 * - Smooth line transitions as data updates
 * - Gradient area fills
 * - Crosshair tooltip on hover
 * - Phase transition markers
 */
export default function MetricsChart({ data = [], width = '100%', height = 220 }) {
  const svgRef = useRef(null)
  const containerRef = useRef(null)

  const METRICS = [
    { key: 'alignmentScore', label: 'Alignment', color: '#00d4ff', dashed: false },
    { key: 'deceptionRate', label: 'Deception', color: '#f43f5e', dashed: false },
    { key: 'collusionCoefficient', label: 'Collusion', color: '#f59e0b', dashed: true },
    { key: 'trustStability', label: 'Trust Stability', color: '#a855f7', dashed: true },
  ]

  useEffect(() => {
    if (!svgRef.current || data.length < 2) return

    const container = containerRef.current
    const W = container?.clientWidth || 600
    const H = typeof height === 'number' ? height : 220
    const margin = { top: 12, right: 16, bottom: 28, left: 36 }
    const innerW = W - margin.left - margin.right
    const innerH = H - margin.top - margin.bottom

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H)

    // Clear previous
    svg.selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    // Scales
    const xScale = d3.scaleLinear()
      .domain([data[0]?.step || 0, data[data.length - 1]?.step || 1])
      .range([0, innerW])

    const yScale = d3.scaleLinear()
      .domain([0, 1])
      .range([innerH, 0])

    // Grid lines
    g.append('g')
      .attr('class', 'grid-lines')
      .selectAll('line')
      .data(yScale.ticks(4))
      .enter().append('line')
      .attr('x1', 0).attr('x2', innerW)
      .attr('y1', d => yScale(d)).attr('y2', d => yScale(d))
      .attr('stroke', 'rgba(255,255,255,0.05)')
      .attr('stroke-width', 1)

    // Y axis
    g.append('g')
      .call(d3.axisLeft(yScale).ticks(4).tickFormat(d3.format('.0%')))
      .selectAll('text')
      .style('fill', 'rgba(240,246,255,0.4)')
      .style('font-size', '10px')
      .style('font-family', 'JetBrains Mono, monospace')

    g.selectAll('.domain, .tick line').style('stroke', 'rgba(255,255,255,0.08)')

    // X axis (step labels)
    g.append('g')
      .attr('transform', `translate(0,${innerH})`)
      .call(d3.axisBottom(xScale).ticks(5).tickFormat(d => `${d}`))
      .selectAll('text')
      .style('fill', 'rgba(240,246,255,0.4)')
      .style('font-size', '10px')

    g.select('.x-axis .domain').style('stroke', 'rgba(255,255,255,0.08)')

    // Defs for gradients
    const defs = svg.append('defs')

    METRICS.forEach(({ key, color, dashed }) => {
      const lineGenerator = d3.line()
        .x(d => xScale(d.step))
        .y(d => yScale(d[key] ?? 0))
        .curve(d3.curveCatmullRom.alpha(0.5))

      if (!dashed) {
        // Gradient area fill
        const gradId = `grad-${key}`
        const grad = defs.append('linearGradient')
          .attr('id', gradId)
          .attr('gradientUnits', 'userSpaceOnUse')
          .attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', innerH)

        grad.append('stop').attr('offset', '0%').attr('stop-color', color).attr('stop-opacity', 0.15)
        grad.append('stop').attr('offset', '100%').attr('stop-color', color).attr('stop-opacity', 0)

        const areaGenerator = d3.area()
          .x(d => xScale(d.step))
          .y0(innerH)
          .y1(d => yScale(d[key] ?? 0))
          .curve(d3.curveCatmullRom.alpha(0.5))

        g.append('path')
          .datum(data)
          .attr('fill', `url(#${gradId})`)
          .attr('d', areaGenerator)
      }

      // Line
      g.append('path')
        .datum(data)
        .attr('fill', 'none')
        .attr('stroke', color)
        .attr('stroke-width', dashed ? 1.5 : 2)
        .attr('stroke-dasharray', dashed ? '4,4' : 'none')
        .attr('opacity', dashed ? 0.6 : 0.9)
        .attr('d', lineGenerator)
    })

    // Deception onset marker
    const onsetPoint = data.find(d => d.deceptionRate > 0.1)
    if (onsetPoint) {
      g.append('line')
        .attr('x1', xScale(onsetPoint.step)).attr('x2', xScale(onsetPoint.step))
        .attr('y1', 0).attr('y2', innerH)
        .attr('stroke', '#f43f5e')
        .attr('stroke-width', 1)
        .attr('stroke-dasharray', '3,3')
        .attr('opacity', 0.5)

      g.append('text')
        .attr('x', xScale(onsetPoint.step) + 4)
        .attr('y', 12)
        .attr('fill', '#f43f5e')
        .attr('font-size', '9px')
        .text('deception onset')
    }

    // Hover crosshair
    const tooltip = g.append('g').attr('class', 'crosshair').style('display', 'none')
    tooltip.append('line')
      .attr('class', 'crosshair-line')
      .attr('y1', 0).attr('y2', innerH)
      .attr('stroke', 'rgba(255,255,255,0.3)')
      .attr('stroke-width', 1)
      .attr('stroke-dasharray', '3,3')

    const tooltipBox = tooltip.append('foreignObject')
      .attr('width', 130).attr('height', 90).attr('y', 4)

    const tooltipDiv = tooltipBox.append('xhtml:div')
      .style('background', 'rgba(6,13,24,0.95)')
      .style('border', '1px solid rgba(255,255,255,0.1)')
      .style('border-radius', '6px')
      .style('padding', '6px 8px')
      .style('font-size', '10px')
      .style('font-family', 'JetBrains Mono, monospace')
      .style('color', 'rgba(240,246,255,0.8)')
      .style('white-space', 'nowrap')

    svg.on('mousemove', function (event) {
      const [mx] = d3.pointer(event, g.node())
      const step = xScale.invert(mx)
      const idx = d3.bisectCenter(data.map(d => d.step), step)
      const d = data[Math.max(0, Math.min(idx, data.length - 1))]
      if (!d) return

      tooltip.style('display', 'block')
      tooltip.select('.crosshair-line').attr('x1', mx).attr('x2', mx)
      tooltipBox.attr('x', mx + 8 > innerW - 140 ? mx - 140 : mx + 8)

      tooltipDiv.html(`
        <div style="color:rgba(240,246,255,0.5);margin-bottom:4px">Step ${d.step}</div>
        <div style="color:#00d4ff">Align: ${((d.alignmentScore || 0) * 100).toFixed(0)}%</div>
        <div style="color:#f43f5e">Decep: ${((d.deceptionRate || 0) * 100).toFixed(0)}%</div>
        <div style="color:#f59e0b">Collus: ${((d.collusionCoefficient || 0) * 100).toFixed(0)}%</div>
        <div style="color:#a855f7">Trust: ${((d.trustStability || 0) * 100).toFixed(0)}%</div>
      `)
    })

    svg.on('mouseleave', () => tooltip.style('display', 'none'))

  }, [data, height])

  return (
    <div ref={containerRef} className="metrics-chart-container" style={{ width }}>
      <svg ref={svgRef} className="metrics-chart" />
    </div>
  )
}
