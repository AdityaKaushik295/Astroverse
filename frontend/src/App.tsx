import { NavLink, Route, Routes } from 'react-router-dom'
import About from './pages/About'
import Evolution from './pages/Evolution'
import Galaxy from './pages/Galaxy'
import Hrd from './pages/Hrd'
import Overview from './pages/Overview'
import Stellar from './pages/Stellar'

const links = [
  ['/', 'Overview'],
  ['/galaxies', 'Galaxy Explorer'],
  ['/stars', 'Stellar Analysis'],
  ['/hr-diagram', 'HR Diagram'],
  ['/evolution', 'Evolution Simulator'],
  ['/about', 'Methodology'],
] as const

export default function App() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-void/85 backdrop-blur">
        <nav className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3" aria-label="Main">
          <span className="font-display text-2xl">AstroVerse</span>
          {links.map(([to, label]) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) => `border-b-2 py-1 text-sm ${isActive ? 'border-cyan text-ink' : 'border-transparent text-mute hover:text-ink'}`}
            >
              {label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-8">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/galaxies" element={<Galaxy />} />
          <Route path="/stars" element={<Stellar />} />
          <Route path="/hr-diagram" element={<Hrd />} />
          <Route path="/evolution" element={<Evolution />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<p className="text-mute">Page not found.</p>} />
        </Routes>
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-8 text-xs text-mute">
        Data: ESA Gaia DR3, SDSS-IV MaStar, MIST, Galaxy Zoo. See Methodology for sources, citations and limitations.
      </footer>
    </div>
  )
}
