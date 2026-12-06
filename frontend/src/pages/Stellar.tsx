import type { Data, Layout } from 'plotly.js'
import { useEffect, useState } from 'react'
import { getJSON, useApi } from '../api'
import type { StellarResult } from '../api'
import MiniHrd from '../components/MiniHrd'
import Plot, { axisStyle } from '../components/Plot'
import { Bar, Chip, NeedsData, Notice, PageHead, Panel, Row } from '../components/ui'

type Samples = { samples: { id: string; teff_class_cat: string; teff_cat: number }[]; metrics: Record<string, number | string | number[] | string[] | number[][]> }

export default function Stellar() {
  const list = useApi<Samples>('/api/stellar/samples')
  const [sid, setSid] = useState<string | null>(null)
  const [res, setRes] = useState<StellarResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [normalised, setNormalised] = useState(true)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (list.data && !sid && list.data.samples.length) setSid(list.data.samples[0].id)
  }, [list.data, sid])
  useEffect(() => {
    if (!sid) return
    setBusy(true)
    getJSON<StellarResult>(`/api/stellar/sample/${encodeURIComponent(sid)}`)
      .then((r) => (setRes(r), setErr(null)))
      .catch((e: Error) => setErr(e.message))
      .finally(() => setBusy(false))
  }, [sid])

  const upload = async (f: File | undefined) => {
    if (!f) return
    const fd = new FormData()
    fd.append('file', f)
    setBusy(true)
    try {
      setRes(await getJSON<StellarResult>('/api/stellar/classify', { method: 'POST', body: fd }))
      setSid(null)
      setErr(null)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const traces: Data[] = res ? [{ type: 'scatter', mode: 'lines', x: res.wavelength_A, y: normalised ? res.flux_normalised : res.flux, line: { width: 1, color: '#6fd3ff' }, hovertemplate: '%{x:.0f} Å<br>%{y:.3f}<extra></extra>', showlegend: false }] : []
  const lines = res?.lines ?? []
  const layout: Partial<Layout> = {
    xaxis: { title: { text: 'Wavelength (Å, vacuum)' }, ...axisStyle },
    yaxis: { title: { text: normalised ? 'Continuum-normalised flux' : 'Relative flux (1 at 5500 Å)' }, ...axisStyle },
    shapes: lines.map((l) => ({ type: 'line', x0: l.wavelength_A, x1: l.wavelength_A, yref: 'paper', y0: 0, y1: 1, line: { color: '#ffb45466', width: 1, dash: 'dot' } })),
    annotations: lines.map((l, i) => ({ x: l.wavelength_A, y: 1, yref: 'paper', text: l.line, showarrow: false, textangle: -90, yanchor: 'top', xanchor: i % 2 ? 'left' : 'right', font: { size: 10, color: '#ffb454' } })),
  }
  const g = res?.gaia
  const hl = g && g.abs_mag_G !== null && g.BP_RP !== null ? { x: g.BP_RP, y: g.abs_mag_G, label: `MaStar ${res?.id}` } : null
  const probs = res ? Object.entries(res.PRED.class_probabilities).sort((a, b) => b[1] - a[1]) : []

  return (
    <>
      <PageHead title="Stellar analysis">
        Classify a star from its optical spectrum. Classes here are temperature bins that approximate the Harvard sequence, not genuine MK spectral types.
      </PageHead>
      <NeedsData error={list.error ?? err} hint="python -m astroverse.data.prepare_mastar && python -m astroverse.ml.train_stellar" />
      <div className="mt-4 grid gap-4 lg:grid-cols-[1fr_380px]">
        <div className="space-y-4">
          <Panel title="Spectrum">
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <label className="text-sm text-mute" htmlFor="sample">Sample star</label>
              <select id="sample" value={sid ?? ''} onChange={(e) => setSid(e.target.value)}>
                {list.data?.samples.map((s) => <option key={s.id} value={s.id}>{s.id} ({s.teff_class_cat}, {Math.round(s.teff_cat)} K)</option>)}
              </select>
              <label className="rounded-md border border-line px-3 py-1 text-sm text-mute hover:text-ink">
                Upload spectrum (.csv or .txt)
                <input type="file" accept=".csv,.txt,.dat" className="sr-only" onChange={(e) => upload(e.target.files?.[0])} />
              </label>
              <Chip active={normalised} onClick={() => setNormalised(!normalised)}>Continuum-normalised</Chip>
            </div>
            {busy && <p className="text-sm text-mute">Analysing…</p>}
            {res && <Plot data={traces} layout={layout} height={420} />}
            <p className="mt-2 text-xs text-mute">Upload two columns: vacuum wavelength in Å and flux, covering 3700–9000 Å. Dotted lines mark notable features; their depths are in the table.</p>
          </Panel>
          {hl && (
            <Panel title="Where it sits on the HR diagram" tag="CALC">
              <MiniHrd highlight={hl} />
              <p className="mt-2 text-xs text-mute">Position from Gaia DR3 G, BP−RP and parallax (positional crossmatch within 3″). Extinction is not corrected, which matters for distant stars.</p>
            </Panel>
          )}
          {res && !hl && res.id !== 'upload' && <Notice>This star has no precise Gaia parallax in the crossmatch, so it is not placed on the HR diagram.</Notice>}
        </div>
        {res && (
          <div className="space-y-4">
            <Panel title="Predicted class" tag="PRED">
              <p className="font-display text-4xl">{res.PRED.class}</p>
              <p className="text-sm text-mute">{res.class_info.colour}, {res.class_info.teff_range}</p>
              <p className="mt-2 text-sm">{res.class_info.features}</p>
              <div className="mt-3 space-y-1">{probs.map(([c, p]) => <Bar key={c} label={c} value={p} />)}</div>
            </Panel>
            <Panel title="Stellar parameters">
              <Row k="Teff (model prediction)" v={`${Math.round(res.PRED.teff_K).toLocaleString()} K`} tag="PRED" />
              <Row k="log g (model prediction)" v={res.PRED.logg.toFixed(2)} tag="PRED" />
              <Row k="[Fe/H] (model prediction)" v={res.PRED.feh.toFixed(2)} tag="PRED" />
              {res.CAT && (
                <>
                  <Row k="Teff (MaStar VAC)" v={`${Math.round(res.CAT.teff_K).toLocaleString()} K`} tag="CAT" />
                  <Row k="log g (MaStar VAC)" v={res.CAT.logg.toFixed(2)} tag="CAT" />
                  <Row k="[Fe/H] (MaStar VAC)" v={res.CAT.feh.toFixed(2)} tag="CAT" />
                </>
              )}
              {g && (
                <>
                  <Row k="Gaia G magnitude" v={g.G_mag.toFixed(2)} tag="OBS" />
                  <Row k="Corrected parallax" v={`${g.parallax_corrected_mas.toFixed(2)} mas`} tag="CALC" />
                  {g.abs_mag_G !== null && <Row k="Absolute magnitude M_G" v={g.abs_mag_G.toFixed(2)} tag="CALC" />}
                </>
              )}
              <p className="mt-2 text-xs text-mute">The model reproduces the MaStar pipeline's parameters; it is not an independent measurement. Typical test errors: {Object.entries(res.PRED.typical_error).map(([k, v]) => `${k.replace('mae_', '')} ${v.toFixed(2)}`).join(', ') || 'n/a'} (log₁₀ Teff, log g, [Fe/H] units).</p>
            </Panel>
            <Panel title="Spectral features" tag="CALC">
              {res.lines.map((l) => <Row key={l.line} k={`${l.line} (${l.wavelength_A.toFixed(0)} Å)`} v={l.depth.toFixed(2)} />)}
              <p className="mt-2 text-xs text-mute">Depth = 1 − line centre ÷ nearby continuum. Positive means absorption. Ca II H and K and Na D can include interstellar absorption.</p>
            </Panel>
            <Notice>{res.caveat}</Notice>
          </div>
        )}
      </div>
    </>
  )
}
