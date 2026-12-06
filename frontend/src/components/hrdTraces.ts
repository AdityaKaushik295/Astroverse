import type { Data } from 'plotly.js'
import type { HrdPoints } from '../api'

export const REGIONS = [
  { code: 0, name: 'main_sequence', label: 'Main sequence', color: '#6fd3ff' },
  { code: 1, name: 'giant', label: 'Red giants', color: '#ff8a5c' },
  { code: 2, name: 'white_dwarf', label: 'White dwarfs', color: '#e8edf9' },
  { code: 3, name: 'supergiant', label: 'Supergiants', color: '#ffb454' },
]
export const CLASSES = ['OB', 'A', 'F', 'G', 'K', 'M']
const COLORSCALE: [number, string][] = [
  [0, '#5f9bff'],
  [0.3, '#dfeaff'],
  [0.55, '#ffd9a0'],
  [0.8, '#ff9a52'],
  [1, '#ff5a36'],
]
const HOVER = 'Gaia DR3 %{customdata[0]}<br>BP−RP %{customdata[2]:.2f} mag<br>M_G %{customdata[1]:.2f} mag<br>Teff (GSP-Phot) %{customdata[3]} K<extra></extra>'

export function hrdTraces(p: HrdPoints, colourBy: 'colour' | 'region'): Data[] {
  const cd = (idx: number[]) => idx.map((i) => [p.id[i], p.mg[i], p.bp_rp[i], p.teff[i] ?? 'n/a'])
  const all = p.id.map((_, i) => i)
  if (colourBy === 'colour') {
    return [
      {
        type: 'scattergl', mode: 'markers', name: 'Gaia stars',
        x: p.x, y: p.y, customdata: cd(all), hovertemplate: HOVER, showlegend: false,
        marker: { size: 3, opacity: 0.8, color: p.bp_rp, colorscale: COLORSCALE, cmin: -0.5, cmax: 3.5 },
      },
    ]
  }
  return REGIONS.map((r) => {
    const idx = all.filter((i) => p.region[i] === r.code)
    return {
      type: 'scattergl', mode: 'markers', name: r.label,
      x: idx.map((i) => p.x[i]), y: idx.map((i) => p.y[i]), customdata: cd(idx), hovertemplate: HOVER,
      marker: { size: 3, opacity: 0.8, color: r.color },
    } as Data
  })
}
