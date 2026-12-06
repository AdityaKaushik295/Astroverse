import { useEffect, useState } from 'react'

export async function getJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init)
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      if (j.detail) detail = String(j.detail)
    } catch {
      /* keep status text */
    }
    throw new Error(detail)
  }
  return r.json() as Promise<T>
}

export function useApi<T>(url: string | null) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!url) return
    let live = true
    setLoading(true)
    setError(null)
    getJSON<T>(url)
      .then((d) => live && setData(d))
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setLoading(false))
    return () => {
      live = false
    }
  }, [url])
  return { data, error, loading }
}

export type Health = { hrd: boolean; evolution: boolean; stellar: boolean; galaxy: boolean; hints: Record<string, string> }
export type HrdMeta = {
  n_stars: number
  n_with_teff: number
  n_with_lum: number
  region_stats: Record<string, { label: string; count: number; median_mg: number | null; median_bp_rp: number | null }>
  teff_class_counts: Record<string, number>
  acknowledgement: string
  selection: string
}
export type HrdPoints = {
  n_in_view: number
  n_returned: number
  subsampled: boolean
  id: string[]
  x: number[]
  y: number[]
  bp_rp: number[]
  mg: number[]
  teff: (number | null)[]
  region: number[]
}
export type StarDetail = {
  source_id: string
  OBS: Record<string, number | null>
  CALC: Record<string, number | string | null>
  CAT: Record<string, number | string | null>
}
export type Track = {
  mass: number
  feh_used: number
  log_age: number[]
  log_L: number[]
  log_Teff: number[]
  log_R: number[]
  log_g: number[]
  star_mass: number[]
  phase: number[]
  radius_calc: number[]
  stages: { code: number; name: string; start_index: number }[]
  end_age_yr: number
  fate: { title: string; text: string; note: string; simulated: boolean }
}
export type EvoMeta = { feh: number[]; mass_min: number; mass_max: number; n_tracks: number; source: string }
export type StellarResult = {
  id: string
  wavelength_A: number[]
  flux: number[]
  flux_normalised: number[]
  lines: { line: string; wavelength_A: number; depth: number }[]
  PRED: {
    class: string
    class_probabilities: Record<string, number>
    teff_K: number
    logg: number
    feh: number
    class_from_predicted_teff: string
    typical_error: Record<string, number>
  }
  class_info: { teff_range: string; colour: string; features: string }
  caveat: string
  CAT?: { teff_K: number; logg: number; feh: number; teff_class: string; source: string }
  gaia?: { source_id: string; separation_arcsec: number; G_mag: number; BP_RP: number | null; parallax_corrected_mas: number; abs_mag_G: number | null } | null
}
export type GalaxyResult = {
  PRED: { heads: Record<string, Record<string, number>>; category: string; flags: string[] }
  head_titles: Record<string, string>
  cam: { head: string; answer: string; image: string }
  image: string
  warnings: string[]
  caveat: string
  catalogue?: { id: string; ra: number | null; dec: number | null; volunteer: Record<string, Record<string, number>>; volunteer_category: string; source: string }
}
export type GalaxySamples = { samples: { id: string; file: string; volunteer_category: string | null }[] }
