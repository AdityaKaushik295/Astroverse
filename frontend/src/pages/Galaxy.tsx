import { useState } from 'react'
import { getJSON, useApi } from '../api'
import type { GalaxyResult, GalaxySamples } from '../api'
import { Bar, NeedsData, Notice, PageHead, Panel, Prov } from '../components/ui'

type Source = { kind: 'sample'; id: string } | { kind: 'upload'; file: File }

export default function Galaxy() {
  const list = useApi<GalaxySamples>('/api/galaxy/samples')
  const [res, setRes] = useState<GalaxyResult | null>(null)
  const [src, setSrc] = useState<Source | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const run = async (s: Source, head?: string, answer?: string) => {
    setBusy(true)
    const q = head ? `?head=${head}&answer=${encodeURIComponent(answer ?? '')}` : ''
    try {
      if (s.kind === 'sample') setRes(await getJSON<GalaxyResult>(`/api/galaxy/sample/${encodeURIComponent(s.id)}${q}`))
      else {
        const fd = new FormData()
        fd.append('file', s.file)
        setRes(await getJSON<GalaxyResult>(`/api/galaxy/classify${q}`, { method: 'POST', body: fd }))
      }
      setSrc(s)
      setErr(null)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const camOptions = res ? Object.entries(res.PRED.heads).flatMap(([h, a]) => Object.keys(a).map((k) => `${h}:${k}`)) : []
  const smooth = res ? res.PRED.heads.smooth_or_featured.smooth > 0.5 : false

  return (
    <>
      <PageHead title="Galaxy explorer">
        Upload a galaxy image or pick a sample. The model answers Galaxy Zoo morphology questions, then we derive a plain-language category. These are not Hubble types.
      </PageHead>
      <NeedsData error={list.error ?? err} hint="train on Colab, then copy models/galaxy and data/samples/galaxies (see README)" />
      <div className="mt-4 grid gap-4 lg:grid-cols-[360px_1fr]">
        <div className="space-y-4">
          <Panel title="Choose a galaxy">
            <label className="block rounded-md border border-dashed border-line px-3 py-4 text-center text-sm text-mute hover:text-ink">
              Upload a JPEG or PNG
              <input type="file" accept="image/png,image/jpeg" className="sr-only" onChange={(e) => e.target.files?.[0] && run({ kind: 'upload', file: e.target.files[0] })} />
            </label>
            <p className="mt-3 mb-2 text-sm text-mute">Sample galaxies (held out from training)</p>
            <div className="grid grid-cols-3 gap-2">
              {list.data?.samples.map((s) => (
                <button key={s.id} type="button" onClick={() => run({ kind: 'sample', id: s.id })} title={s.volunteer_category ?? s.id}
                  className={`overflow-hidden rounded border ${src?.kind === 'sample' && src.id === s.id ? 'border-cyan' : 'border-line'}`}>
                  <img src={`/samples/galaxies/${s.file}`} alt={`Galaxy ${s.id}`} className="aspect-square w-full object-cover" />
                </button>
              ))}
            </div>
          </Panel>
          <Notice kind="warn">Best results come from centred survey cutouts like the samples. Colourful press images or wide fields are out of distribution and may be misclassified.</Notice>
        </div>
        <div className="space-y-4">
          {busy && <p className="text-mute">Analysing…</p>}
          {!res && !busy && <p className="text-mute">Select a galaxy to begin.</p>}
          {res && (
            <>
              <div className="grid gap-4 md:grid-cols-2">
                <Panel title="Image"><img src={res.image} alt="Input galaxy" className="w-full rounded" /></Panel>
                <Panel title="Where the model looked" tag="PRED">
                  <img src={res.cam.image} alt={`Grad-CAM for ${res.cam.head} ${res.cam.answer}`} className="w-full rounded" />
                  <label className="mt-2 block text-xs text-mute" htmlFor="cam">Explain this answer (Grad-CAM)</label>
                  <select id="cam" className="w-full" value={`${res.cam.head}:${res.cam.answer}`} onChange={(e) => { const [h, a] = e.target.value.split(':'); if (src) run(src, h, a) }}>
                    {camOptions.map((o) => <option key={o} value={o}>{res.head_titles[o.split(':')[0]]} → {o.split(':')[1]}</option>)}
                  </select>
                </Panel>
              </div>
              <Panel title="Derived category" tag="PRED">
                <p className="font-display text-3xl">{res.PRED.category}</p>
                {res.PRED.flags.map((f) => <p key={f} className="text-sm text-amber">{f}</p>)}
                {res.catalogue && (
                  <p className="mt-2 text-sm text-mute">
                    Volunteer category: <span className="text-ink">{res.catalogue.volunteer_category}</span> <Prov tag="CAT" />
                    {res.catalogue.ra !== null && ` · RA ${res.catalogue.ra?.toFixed(4)}°, Dec ${res.catalogue.dec?.toFixed(4)}°`}
                  </p>
                )}
              </Panel>
              <Panel title="Answers and confidence" tag="PRED">
                <div className="grid gap-4 md:grid-cols-2">
                  {Object.entries(res.PRED.heads).map(([h, a]) => (
                    <div key={h}>
                      <p className="mb-1 text-sm">{res.head_titles[h]}{smooth && h !== 'smooth_or_featured' && h !== 'merging' ? <span className="text-mute"> (meaningful for featured galaxies only)</span> : null}</p>
                      <div className="space-y-1">
                        {Object.entries(a).map(([k, v]) => <Bar key={k} label={k} value={v} color={res.catalogue ? 'bg-cyan' : 'bg-cyan'} />)}
                      </div>
                      {res.catalogue?.volunteer[h] && (
                        <p className="mt-1 text-xs text-mute">Volunteers: {Object.entries(res.catalogue.volunteer[h]).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(', ')}</p>
                      )}
                    </div>
                  ))}
                </div>
              </Panel>
              {res.warnings.map((w) => <Notice key={w} kind="warn">{w}</Notice>)}
              <Notice>{res.caveat}</Notice>
            </>
          )}
        </div>
      </div>
    </>
  )
}
