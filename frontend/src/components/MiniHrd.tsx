import type { Data } from 'plotly.js'
import { useApi } from '../api'
import type { HrdPoints } from '../api'
import Plot, { axisStyle } from './Plot'
import { hrdTraces } from './hrdTraces'

export default function MiniHrd({ highlight, height = 320, points = 12000 }: { highlight?: { x: number; y: number; label: string } | null; height?: number; points?: number }) {
  const { data, error } = useApi<HrdPoints>(`/api/hrd/points?mode=obs&x0=-0.6&x1=4.2&y0=-3&y1=17&max_points=${points}`)
  if (error) return <p className="text-sm text-mute">HR diagram unavailable: {error}</p>
  if (!data) return <p className="text-sm text-mute">Loading HR diagram…</p>
  const traces: Data[] = hrdTraces(data, 'colour')
  if (highlight)
    traces.push({
      type: 'scatter', mode: 'markers+text', x: [highlight.x], y: [highlight.y], text: [highlight.label], textposition: 'top right',
      textfont: { color: '#ffb454' }, marker: { symbol: 'diamond', size: 12, color: '#ffb454', line: { color: '#fff', width: 1 } },
      hoverinfo: 'skip', showlegend: false,
    })
  return (
    <Plot
      data={traces}
      height={height}
      layout={{
        xaxis: { title: { text: 'BP − RP colour (mag)' }, range: [-0.6, 4.2], ...axisStyle },
        yaxis: { title: { text: 'Absolute magnitude M_G (mag)' }, range: [17, -3], ...axisStyle },
        dragmode: false,
      }}
    />
  )
}
