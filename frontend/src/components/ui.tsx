import type { ReactNode } from 'react'

export const PROV: Record<string, { label: string; cls: string; tip: string }> = {
  OBS: { label: 'Observed', cls: 'text-cyan border-cyan/50', tip: 'Measured directly by the instrument or survey.' },
  CAT: { label: 'Catalogue', cls: 'text-violet border-violet/50', tip: 'Catalogue value, often model-derived rather than a direct measurement.' },
  CALC: { label: 'Calculated', cls: 'text-amber border-amber/50', tip: 'Computed by AstroVerse from other values with a standard formula.' },
  PRED: { label: 'ML prediction', cls: 'text-rose border-rose/50', tip: 'Predicted by an AstroVerse model. Not an independent measurement.' },
  MODEL: { label: 'Theory', cls: 'text-lime border-lime/50', tip: 'Output of a theoretical stellar-evolution model (MIST).' },
}

export function Prov({ tag }: { tag: keyof typeof PROV }) {
  const p = PROV[tag]
  return (
    <span title={p.tip} className={`inline-block rounded border px-1.5 py-px text-[11px] leading-4 ${p.cls}`}>
      {p.label}
    </span>
  )
}

export function Panel({ title, tag, children, className = '' }: { title?: string; tag?: keyof typeof PROV; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-lg border border-line bg-panel/90 p-4 ${className}`}>
      {title && (
        <header className="mb-3 flex items-center justify-between gap-2">
          <h3 className="text-lg">{title}</h3>
          {tag && <Prov tag={tag} />}
        </header>
      )}
      {children}
    </section>
  )
}

export function Row({ k, v, tag }: { k: string; v: ReactNode; tag?: keyof typeof PROV }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/60 py-1.5 text-sm last:border-0">
      <span className="text-mute">{k}</span>
      <span className="flex items-center gap-2 text-right">
        {v}
        {tag && <Prov tag={tag} />}
      </span>
    </div>
  )
}

export function Notice({ kind = 'info', children }: { kind?: 'info' | 'warn' | 'error'; children: ReactNode }) {
  const c = { info: 'border-line text-mute', warn: 'border-amber/60 text-amber', error: 'border-rose/60 text-rose' }[kind]
  return <div role={kind === 'error' ? 'alert' : undefined} className={`rounded-md border px-3 py-2 text-sm ${c}`}>{children}</div>
}

export function Bar({ label, value, color = 'bg-cyan' }: { label: string; value: number; color?: string }) {
  return (
    <div className="flex items-center gap-2 text-sm">
      <span className="w-40 shrink-0 truncate text-mute" title={label}>{label}</span>
      <div className="h-2 flex-1 rounded bg-panel2">
        <div className={`h-2 rounded ${color}`} style={{ width: `${Math.round(value * 100)}%` }} />
      </div>
      <span className="w-12 text-right">{(value * 100).toFixed(0)}%</span>
    </div>
  )
}

export function Chip({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`rounded-full border px-3 py-1 text-sm transition-colors ${active ? 'border-cyan bg-cyan/15 text-cyan' : 'border-line text-mute hover:text-ink'}`}
    >
      {children}
    </button>
  )
}

export function NeedsData({ error, hint }: { error: string | null; hint?: string }) {
  if (!error) return null
  return (
    <Notice kind="error">
      {error}
      {hint && <div className="mt-1 text-mute">Fix: <code>{hint}</code></div>}
    </Notice>
  )
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-6 max-w-3xl">
      <h1 className="text-4xl">{title}</h1>
      {children && <p className="mt-2 text-mute">{children}</p>}
    </div>
  )
}

export function fmtAge(yr: number) {
  if (yr >= 1e9) return `${(yr / 1e9).toFixed(3)} Gyr`
  if (yr >= 1e6) return `${(yr / 1e6).toFixed(2)} Myr`
  return `${Math.round(yr).toLocaleString()} yr`
}
