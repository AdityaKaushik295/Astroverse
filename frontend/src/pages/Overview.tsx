import { Link } from 'react-router-dom'
import { useApi } from '../api'
import type { Health } from '../api'
import MiniHrd from '../components/MiniHrd'
import { Notice } from '../components/ui'

const modules = [
  { to: '/galaxies', name: 'Galaxy Explorer', scale: 'Galactic scale', what: 'Classify galaxy morphology from images with Grad-CAM explanations.', data: 'Galaxy Zoo DECaLS', key: 'galaxy' },
  { to: '/stars', name: 'Stellar Analysis', scale: 'Stellar scale', what: 'Predict temperature class, Teff, log g and [Fe/H] from optical spectra.', data: 'SDSS-IV MaStar, Gaia', key: 'stellar' },
  { to: '/hr-diagram', name: 'HR Diagram', scale: 'Stellar populations', what: 'Explore about 100 pc of real stars: zoom, filter and inspect individual stars.', data: 'Gaia DR3', key: 'hrd' },
  { to: '/evolution', name: 'Evolution Simulator', scale: 'Stellar lifetimes', what: 'Move a star through its life on the same diagram using theoretical tracks.', data: 'MIST v1.2', key: 'evolution' },
] as const

export default function Overview() {
  const health = useApi<Health>('/api/health')
  const h = health.data
  return (
    <>
      <section className="grid items-center gap-8 lg:grid-cols-[1fr_1.1fr]">
        <div>
          <h1 className="text-6xl leading-none">AstroVerse</h1>
          <p className="mt-4 max-w-xl text-lg text-mute">
            One diagram connects the stars you can measure with the stars theory predicts. Explore real Gaia, SDSS and Galaxy Zoo data, from whole galaxies down to single stars, and watch theoretical stars evolve across the same chart.
          </p>
          <p className="mt-3 max-w-xl text-sm text-mute">Every number is tagged: observed, catalogue, calculated, ML-predicted or theoretical.</p>
        </div>
        <div className="rounded-lg border border-line bg-panel/80 p-2"><MiniHrd height={360} points={8000} /></div>
      </section>
      {health.error && <div className="mt-6"><Notice kind="error">Cannot reach the API: {health.error}. Start it with <code>uvicorn astroverse.api.app:app --port 8000</code>.</Notice></div>}
      <section className="mt-10 divide-y divide-line rounded-lg border border-line bg-panel/80">
        {modules.map((m) => {
          const ok = h ? h[m.key] : null
          return (
            <Link key={m.to} to={m.to} className="grid gap-1 px-5 py-4 hover:bg-panel2/70 md:grid-cols-[220px_1fr_180px_120px] md:items-baseline md:gap-4">
              <span className="font-display text-2xl">{m.name}</span>
              <span className="text-sm text-mute">{m.what}</span>
              <span className="text-sm text-mute">{m.scale} · {m.data}</span>
              <span className={`text-sm ${ok ? 'text-lime' : 'text-amber'}`}>{ok === null ? '' : ok ? 'Data ready' : 'Setup needed'}</span>
            </Link>
          )
        })}
      </section>
    </>
  )
}
