import type { Config, Data, Layout, PlotMouseEvent, PlotRelayoutEvent } from 'plotly.js'
import Plotly from 'plotly.js-gl2d-dist-min'
import createPlotlyComponent from 'react-plotly.js/factory'

const PlotlyComponent = createPlotlyComponent(Plotly)

const baseLayout: Partial<Layout> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: '#070d1d',
  font: { family: 'IBM Plex Sans, system-ui, sans-serif', color: '#c9d4ee', size: 12 },
  margin: { l: 58, r: 16, t: 14, b: 48 },
  legend: { bgcolor: 'rgba(7,13,29,0.7)', font: { size: 11 }, orientation: 'h', y: -0.2 },
  hoverlabel: { bgcolor: '#111c36', bordercolor: '#1f2f55', font: { color: '#e8edf9' } },
}
export const axisStyle = { gridcolor: '#14213f', zerolinecolor: '#1f2f55', linecolor: '#1f2f55' }

type Props = {
  data: Data[]
  layout?: Partial<Layout>
  height?: number
  onRelayout?: (e: Readonly<PlotRelayoutEvent>) => void
  onClick?: (e: Readonly<PlotMouseEvent>) => void
}

export default function Plot({ data, layout, height = 520, onRelayout, onClick }: Props) {
  const config: Partial<Config> = { displaylogo: false, responsive: true, scrollZoom: true }
  return (
    <PlotlyComponent
      data={data}
      layout={{ ...baseLayout, ...layout, autosize: true }}
      config={config}
      style={{ width: '100%', height }}
      useResizeHandler
      onRelayout={onRelayout}
      onClick={onClick}
    />
  )
}
