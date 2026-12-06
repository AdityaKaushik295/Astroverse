import type { Data } from 'plotly.js'
import { useEffect, useMemo, useRef, useState } from 'react'
import { getJSON, useApi } from '../api'
import type { EvoMeta, HrdPoints, Track } from '../api'
import Plot, { axisStyle } from '../components/Plot'
import { Chip, NeedsData, Notice, PageHead, Panel, Prov, Row, fmtAge } from '../components/ui'

const PHASE_COLOR: Record<number, string> = { [-1]: '#b69cff', 0: '#6fd3ff', 2: '#ff8a5c', 3: '#ffb454', 4: '#ff7a90', 5: '#f06292', 6: '#8de0a5', 9: '#e8edf9' }
const COMPARE_COLORS = ['#93a4c8', '#7e8fb5', '#6a7ba3', '#566a91']

type Pos = { i: number; f: number }
function locate(a: number[], la: number): Pos {
  const hi = a.length - 1
  if (la <= a[0]) return { i: 0, f: 0 }
  if (la >= a[hi]) return { i: hi - 1, f: 1 }
  let l = 0
  let h = hi
  while (h - l > 1) {
    const m = (l + h) >> 1
    if (a[m] <= la) l = m
    else h = m
  }
  return { i: l, f: a[h] === a[l] ? 0 : (la - a[l]) / (a[h] - a[l]) }
}
const lerp = (arr: number[], p: Pos) => arr[p.i] * (1 - p.f) + arr[Math.min(p.i + 1, arr.length - 1)] * p.f

export default function Evolution() {
  const meta = useApi<EvoMeta>('/api/evolution/meta')
  const bg = useApi<HrdPoints>('/api/hrd/points?mode=theory&x0=3&x1=5&y0=-5&y1=7&max_points=15000')
  const [logm, setLogm] = useState(0)
  const [feh, setFeh] = useState(0)
  const [track, setTrack] = useState<Track | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [la, setLa] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [compare, setCompare] = useState<Track[]>([])
  const seq = useRef(0)

  const mass = Math.pow(10, logm)
  useEffect(() => {
    const t = setTimeout(() => {
      const n = ++seq.current
      getJSON<Track>(`/api/evolution/track?mass=${mass.toFixed(3)}&feh=${feh}`)
        .then((d) => {
          if (n !== seq.current) return
          setTrack(d)
          setErr(null)
          const ms = d.stages.find((s) => s.code === 0)
          setLa(d.log_age[ms ? ms.start_index : 0])
        })
        .catch((e: Error) => setErr(e.message))
    }, 150)
    return () => clearTimeout(t)
  }, [mass, feh])

  const lo = track ? track.log_age[0] : 0
  const hi = track ? track.log_age[track.log_age.length - 1] : 1
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => {
      setLa((v) => {
        const nv = v + (hi - lo) / 400
        if (nv >= hi) {
          setPlaying(false)
          return hi
        }
        return nv
      })
    }, 50)
    return () => clearInterval(id)
  }, [playing, lo, hi])

  const pos = useMemo(() => (track ? locate(track.log_age, la) : null), [track, la])
  const cur = track && pos
    ? {
        L: Math.pow(10, lerp(track.log_L, pos)), Teff: Math.pow(10, lerp(track.log_Teff, pos)), R: Math.pow(10, lerp(track.log_R, pos)),
        Rcalc: Math.pow(10, lerp(track.radius_calc, pos)), g: lerp(track.log_g, pos), m: lerp(track.star_mass, pos),
        phase: track.phase[pos.f < 0.5 ? pos.i : Math.min(pos.i + 1, track.phase.length - 1)],
      }
    : null
  const stageName = track && cur ? track.stages.find((s) => s.code === cur.phase)?.name ?? `Phase ${cur.phase}` : ''

  const traces: Data[] = []
  if (bg.data)
    traces.push({
      type: 'scattergl', mode: 'markers', name: 'Gaia stars within 100 pc', x: bg.data.x, y: bg.data.y,
      marker: { size: 2, color: '#6f7fa8', opacity: 0.3 }, hoverinfo: 'skip',
    })
  compare.forEach((c, k) =>
    traces.push({ type: 'scatter', mode: 'lines', name: `${c.mass.toFixed(2)} M☉ (compare)`, x: c.log_Teff, y: c.log_L, line: { width: 1.5, color: COMPARE_COLORS[k % 4], dash: 'dot' }, hoverinfo: 'name' }),
  )
  if (track) {
    track.stages.forEach((s, k) => {
      const end = k + 1 < track.stages.length ? track.stages[k + 1].start_index : track.log_age.length - 1
      const idx = Array.from({ length: end - s.start_index + 1 }, (_, j) => s.start_index + j)
      traces.push({
        type: 'scatter', mode: 'lines', name: s.name, x: idx.map((i) => track.log_Teff[i]), y: idx.map((i) => track.log_L[i]),
        customdata: idx.map((i) => fmtAge(Math.pow(10, track.log_age[i]))), line: { width: 3, color: PHASE_COLOR[s.code] ?? '#93a4c8' },
        hovertemplate: `${s.name}<br>age %{customdata}<extra></extra>`,
      })
    })
    if (cur)
      traces.push({
        type: 'scatter', mode: 'markers', name: 'Current state', x: [Math.log10(cur.Teff)], y: [Math.log10(cur.L)],
        marker: { symbol: 'diamond', size: 14, color: '#ffb454', line: { color: '#fff', width: 1.5 } }, hoverinfo: 'skip',
      })
  }

  const jump = (start: number) => track && setLa(track.log_age[start])
  return (
    <>
      <PageHead title="Stellar evolution simulator">
        Pick a mass and metallicity, then move through time. This interpolates precomputed MIST theoretical tracks. It is not a live stellar-structure simulation.
      </PageHead>
      <NeedsData error={meta.error ?? err} hint="python -m astroverse.data.fetch_mist" />
      <div className="mt-4 grid gap-4 lg:grid-cols-[1fr_360px]">
        <Panel className="p-2">
          <Plot
            height={620}
            data={traces}
            layout={{
              uirevision: 'evo',
              xaxis: { title: { text: 'log₁₀ Teff (K), hotter on the left' }, autorange: 'reversed', ...axisStyle },
              yaxis: { title: { text: 'log₁₀ L / L☉' }, ...axisStyle },
            }}
          />
          <p className="px-2 pb-2 text-xs text-mute">Grey points: observed Gaia stars (catalogue Teff and L). Lines: MIST tracks.</p>
        </Panel>
        <div className="space-y-4">
          <Panel title="Star">
            <label className="block text-sm text-mute" htmlFor="mass">Initial mass: <span className="text-ink">{mass.toFixed(2)} M☉</span></label>
            <input id="mass" type="range" min={Math.log10(meta.data?.mass_min ?? 0.1)} max={Math.log10(meta.data?.mass_max ?? 100)} step={0.005} value={logm} onChange={(e) => setLogm(Number(e.target.value))} />
            <div className="mt-2 flex flex-wrap gap-2">
              {[0.5, 1, 2, 5, 15, 40].map((m) => <Chip key={m} active={Math.abs(mass - m) < 0.02 * m} onClick={() => setLogm(Math.log10(m))}>{m} M☉</Chip>)}
            </div>
            <label className="mt-3 block text-sm text-mute" htmlFor="feh">Metallicity [Fe/H] (nearest tabulated value)</label>
            <select id="feh" value={feh} onChange={(e) => setFeh(Number(e.target.value))}>
              {(meta.data?.feh ?? [0]).map((f) => <option key={f} value={f}>{f > 0 ? '+' : ''}{f.toFixed(2)}</option>)}
            </select>
          </Panel>
          <Panel title="Time">
            <label className="block text-sm text-mute" htmlFor="age">Age: <span className="text-ink">{track ? fmtAge(Math.pow(10, la)) : '–'}</span></label>
            <input id="age" type="range" min={lo} max={hi} step={(hi - lo) / 2000 || 0.001} value={la} onChange={(e) => { setPlaying(false); setLa(Number(e.target.value)) }} />
            <div className="mt-2 flex gap-2">
              <Chip active={playing} onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</Chip>
              <Chip active={false} onClick={() => setLa(Math.max(lo, la - (hi - lo) / 100))}>Back</Chip>
              <Chip active={false} onClick={() => setLa(Math.min(hi, la + (hi - lo) / 100))}>Forward</Chip>
            </div>
            <p className="mt-3 text-xs text-mute">Jump to a stage (short phases are hard to hit with the slider):</p>
            <div className="mt-1 flex flex-wrap gap-2">
              {track?.stages.map((s) => <Chip key={s.code} active={cur?.phase === s.code} onClick={() => jump(s.start_index)}>{s.name}</Chip>)}
            </div>
          </Panel>
          {cur && track && (
            <Panel title="State at this age" tag="MODEL">
              <Row k="Stage" v={stageName} />
              <Row k="Current mass" v={`${cur.m.toFixed(3)} M☉`} />
              <Row k="Luminosity" v={`${cur.L.toPrecision(3)} L☉`} />
              <Row k="Temperature" v={`${Math.round(cur.Teff).toLocaleString()} K`} />
              <Row k="Radius" v={`${cur.R.toPrecision(3)} R☉`} />
              <Row k="log g" v={cur.g.toFixed(2)} />
              <Row k="Radius from L and Teff" v={`${cur.Rcalc.toPrecision(3)} R☉`} tag="CALC" />
              <p className="mt-2 text-xs text-mute">Interpolated between tracks at fixed equivalent evolutionary phase. Metallicity used: {track.feh_used > 0 ? '+' : ''}{track.feh_used.toFixed(2)}. The model track ends at {fmtAge(track.end_age_yr)}.</p>
            </Panel>
          )}
          {track && (
            <Panel title="What happens next">
              <div className="mb-2"><span className="rounded border border-amber/60 px-1.5 py-px text-[11px] text-amber">Annotation, not simulated</span></div>
              <p className="font-display text-lg">{track.fate.title}</p>
              <p className="mt-1 text-sm text-mute">{track.fate.text}</p>
              <p className="mt-2 text-xs text-mute">{track.fate.note}</p>
            </Panel>
          )}
          <Panel title="Compare tracks">
            <div className="flex gap-2">
              <Chip active={false} onClick={() => track && setCompare([...compare, track].slice(-4))}>Add current track</Chip>
              <Chip active={false} onClick={() => setCompare([])}>Clear</Chip>
            </div>
            <p className="mt-2 text-xs text-mute">Dotted lines show stored tracks (up to 4). Change the mass to add another.</p>
          </Panel>
          {meta.data && <Notice><Prov tag="MODEL" /> {meta.data.source}</Notice>}
        </div>
      </div>
    </>
  )
}
