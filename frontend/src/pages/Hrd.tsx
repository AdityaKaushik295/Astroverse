import type { PlotMouseEvent, PlotRelayoutEvent } from 'plotly.js'
import { useEffect, useRef, useState } from 'react'
import { getJSON, useApi } from '../api'
import type { HrdMeta, HrdPoints, StarDetail } from '../api'
import Plot, { axisStyle } from '../components/Plot'
import { CLASSES, REGIONS, hrdTraces } from '../components/hrdTraces'
import { Chip, NeedsData, Notice, PageHead, Panel, Row } from '../components/ui'

type Mode = 'obs' | 'theory'
type View = { x0: number; x1: number; y0: number; y1: number }
const DEFAULT: Record<Mode, View> = {
  obs: { x0: -0.6, x1: 4.2, y0: -3, y1: 17 },
  theory: { x0: 3.3, x1: 4.5, y0: -4, y1: 3.5 },
}

function toggle(set: Set<string>, v: string) {
  const n = new Set(set)
  if (n.has(v)) n.delete(v)
  else n.add(v)
  return n
}

export default function Hrd() {
  const meta = useApi<HrdMeta>('/api/hrd/meta')
  const [mode, setMode] = useState<Mode>('obs')
  const [view, setView] = useState<View>(DEFAULT.obs)
  const [colourBy, setColourBy] = useState<'colour' | 'region'>('colour')
  const [regions, setRegions] = useState<Set<string>>(new Set())
  const [classes, setClasses] = useState<Set<string>>(new Set())
  const [pts, setPts] = useState<HrdPoints | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [star, setStar] = useState<StarDetail | null>(null)
  const seq = useRef(0)

  useEffect(() => {
    const t = setTimeout(() => {
      const n = ++seq.current
      const q = new URLSearchParams({
        mode, x0: String(view.x0), x1: String(view.x1), y0: String(view.y0), y1: String(view.y1),
        max_points: '40000', regions: [...regions].join(','), classes: [...classes].join(','),
      })
      getJSON<HrdPoints>(`/api/hrd/points?${q}`)
        .then((d) => n === seq.current && (setPts(d), setErr(null)))
        .catch((e: Error) => setErr(e.message))
    }, 250)
    return () => clearTimeout(t)
  }, [mode, view, regions, classes])

  const switchMode = (m: Mode) => {
    setMode(m)
    setView(DEFAULT[m])
  }
  const onRelayout = (e: Readonly<PlotRelayoutEvent>) => {
    const r = e as unknown as Record<string, unknown>
    if (r['xaxis.autorange'] || r['yaxis.autorange']) return setView(DEFAULT[mode])
    const v = [r['xaxis.range[0]'], r['xaxis.range[1]'], r['yaxis.range[0]'], r['yaxis.range[1]']]
    if (v.every((x) => typeof x === 'number')) {
      const [a, b, c, d] = v as number[]
      setView({ x0: Math.min(a, b), x1: Math.max(a, b), y0: Math.min(c, d), y1: Math.max(c, d) })
    }
  }
  const onClick = (e: Readonly<PlotMouseEvent>) => {
    const cd = e.points[0]?.customdata as unknown as (string | number)[] | undefined
    if (cd) getJSON<StarDetail>(`/api/hrd/star/${cd[0]}`).then(setStar).catch((x: Error) => setErr(x.message))
  }

  const m = meta.data
  const reversedX = mode === 'theory'
  return (
    <>
      <PageHead title="Hertzsprung–Russell diagram">
        Real Gaia DR3 stars within about 100 parsecs. Drag to zoom, double-click to reset, click a star for its properties.
      </PageHead>
      <NeedsData error={meta.error ?? err} hint="python -m astroverse.data.fetch_gaia" />
      <div className="mt-4 grid gap-4 lg:grid-cols-[1fr_340px]">
        <div>
          <Panel className="p-2">
            {pts && (
              <Plot
                height={600}
                data={hrdTraces(pts, colourBy)}
                onRelayout={onRelayout}
                onClick={onClick}
                layout={{
                  uirevision: mode,
                  xaxis: { title: { text: mode === 'obs' ? 'BP − RP colour (mag), bluer to redder' : 'log₁₀ Teff (K), hotter on the left' }, range: reversedX ? [view.x1, view.x0] : [view.x0, view.x1], ...axisStyle },
                  yaxis: { title: { text: mode === 'obs' ? 'Absolute magnitude M_G (mag), brighter at top' : 'log₁₀ L / L☉' }, range: mode === 'obs' ? [view.y1, view.y0] : [view.y0, view.y1], ...axisStyle },
                }}
              />
            )}
            {!pts && !err && <p className="p-6 text-mute">Loading stars…</p>}
          </Panel>
          {pts && (
            <p className="mt-2 text-sm text-mute">
              Showing {pts.n_returned.toLocaleString()} of {pts.n_in_view.toLocaleString()} stars in view
              {pts.subsampled ? ' (random subsample; zoom in to see all)' : ''}
              {m ? `, from ${m.n_stars.toLocaleString()} in the sample.` : '.'}
            </p>
          )}
        </div>
        <div className="space-y-4">
          <Panel title="Axes and colour">
            <div className="flex flex-wrap gap-2">
              <Chip active={mode === 'obs'} onClick={() => switchMode('obs')}>Observed: M_G vs BP−RP</Chip>
              <Chip active={mode === 'theory'} onClick={() => switchMode('theory')}>Catalogue: L vs Teff</Chip>
            </div>
            {mode === 'theory' && (
              <p className="mt-2 text-xs text-mute">Teff and luminosity come from Gaia GSP-Phot and FLAME. They are model-derived catalogue values for a subset of stars.</p>
            )}
            <div className="mt-3 flex flex-wrap gap-2">
              <Chip active={colourBy === 'colour'} onClick={() => setColourBy('colour')}>Colour index</Chip>
              <Chip active={colourBy === 'region'} onClick={() => setColourBy('region')}>Region</Chip>
            </div>
          </Panel>
          <Panel title="Isolate regions">
            <div className="flex flex-wrap gap-2">
              {REGIONS.map((r) => (
                <Chip key={r.name} active={regions.has(r.name)} onClick={() => setRegions(toggle(regions, r.name))}>{r.label}</Chip>
              ))}
            </div>
            <p className="mt-2 text-xs text-mute">Regions are simple heuristic cuts in M_G and BP−RP, not a formal classification. Leave all off to show everything.</p>
          </Panel>
          <Panel title="Filter by temperature class">
            <div className="flex flex-wrap gap-2">
              {CLASSES.map((c) => (
                <Chip key={c} active={classes.has(c)} onClick={() => setClasses(toggle(classes, c))}>{c}{m ? ` (${(m.teff_class_counts[c] ?? 0).toLocaleString()})` : ''}</Chip>
              ))}
            </div>
            <p className="mt-2 text-xs text-mute">Temperature-based classes from GSP-Phot Teff. Only stars with a Teff are matched.</p>
          </Panel>
          {m && (
            <Panel title="Compare regions">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-mute"><th className="font-normal">Region</th><th className="text-right font-normal">Stars</th><th className="text-right font-normal">Median M_G</th></tr></thead>
                <tbody>
                  {Object.entries(m.region_stats).map(([k, s]) => (
                    <tr key={k} className="border-t border-line/60">
                      <td className="py-1">{s.label.split(' (')[0]}</td>
                      <td className="text-right">{s.count.toLocaleString()}</td>
                      <td className="text-right">{s.median_mg === null ? '–' : s.median_mg.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {m.region_stats.supergiant?.count === 0 && <p className="mt-2 text-xs text-mute">No supergiants exist in a 100 pc volume. See the Evolution Simulator for their theoretical tracks.</p>}
            </Panel>
          )}
          <Panel title={star ? `Gaia DR3 ${star.source_id}` : 'Selected star'}>
            {!star && <p className="text-sm text-mute">Click a star in the diagram.</p>}
            {star && (
              <div>
                {(['OBS', 'CALC', 'CAT'] as const).map((tag) => (
                  <div key={tag} className="mb-2">
                    {Object.entries(star[tag]).map(([k, v]) => (
                      <Row key={k} k={k.replaceAll('_', ' ')} v={v === null ? 'n/a' : String(v)} tag={tag} />
                    ))}
                  </div>
                ))}
              </div>
            )}
          </Panel>
          {m && <Notice>{m.selection} {m.acknowledgement}</Notice>}
        </div>
      </div>
    </>
  )
}
