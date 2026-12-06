import { useApi } from '../api'
import { PROV } from '../components/ui'
import { PageHead, Panel, Prov } from '../components/ui'

type Meta = { provenance: Record<string, string>; gaia_acknowledgement: string }

const refs = [
  'Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1 (Gaia Data Release 3: summary).',
  'Gaia Collaboration, Babusiaux et al. 2018, A&A 616, A10 (Gaia DR2 HR diagrams).',
  'Lindegren et al. 2021, A&A 649, A4 (Gaia EDR3 parallax bias and zero point).',
  'Creevey et al. 2023 and Fouesneau et al. 2023, A&A (Gaia DR3 Apsis: GSP-Phot, FLAME).',
  'Choi et al. 2016, ApJ 823, 102 (MIST I); Dotter 2016, ApJS 222, 8 (MIST 0); Paxton et al. 2011, 2013, 2015 (MESA).',
  'Abdurro’uf et al. 2022, ApJS 259, 35 (SDSS DR17); Yan et al. 2019, AJ 157, 8 (MaStar library); Imig et al. 2022 (MaStar parameters).',
  'Walmsley et al. 2022, MNRAS 509, 3966 (Galaxy Zoo DECaLS); Walmsley et al. 2023, JOSS (Zoobot); Willett et al. 2013, MNRAS 435, 2835 (Galaxy Zoo 2).',
  'Selvaraju et al. 2017, ICCV (Grad-CAM). Morton 2000, ApJS 130, 403 (air to vacuum wavelengths).',
]

export default function About() {
  const meta = useApi<Meta>('/api/meta')
  return (
    <>
      <PageHead title="Scientific methodology">What each number means, where it comes from, and what the models cannot do. Check reference details against the originals before citing.</PageHead>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Provenance tags">
          <div className="space-y-2 text-sm">
            {Object.keys(PROV).map((k) => <p key={k}><Prov tag={k as keyof typeof PROV} /> <span className="text-mute">{meta.data?.provenance[k] ?? PROV[k].tip}</span></p>)}
          </div>
        </Panel>
        <Panel title="Equations">
          <ul className="space-y-1 text-sm text-mute">
            <li>Distance: d = 1000 / ϖ (pc, ϖ in mas), using zero-point-corrected parallaxes with ϖ/σ above 10.</li>
            <li>Absolute magnitude: M_G = G + 5 log₁₀ ϖ − 10 (equal to G − 5 log₁₀ d + 5). Extinction is not corrected.</li>
            <li>Radius: R/R☉ = √(L/L☉) / (Teff/5772 K)².</li>
            <li>Air to vacuum wavelengths: IAU standard formula.</li>
          </ul>
        </Panel>
        <Panel title="HR diagram">
          <p className="text-sm text-mute">Gaia DR3 stars with parallax above 10 mas, ϖ/σ above 10, RUWE below 1.4 and the BP/RP excess-factor cut. A 100 pc volume has negligible but nonzero extinction and almost no massive stars or supergiants. Region labels are heuristic cuts for orientation. Teff and luminosity in the catalogue mode are GSP-Phot and FLAME outputs and are model-dependent.</p>
        </Panel>
        <Panel title="Evolution simulator">
          <p className="text-sm text-mute">MIST v1.2 tracks (solar-scaled, v/vcrit = 0.4) are interpolated linearly in log mass at fixed equivalent evolutionary phase. Metallicity snaps to the nearest tabulated value. The tracks begin at the pre-main sequence, not at protostar collapse, and end before supernovae. Planetary nebulae, supernovae and remnants are annotations from approximate mass thresholds, not simulated.</p>
        </Panel>
        <Panel title="Stellar classifier">
          <p className="text-sm text-mute">MaStar spectra (R ≈ 1800, 3622–10354 Å) are resampled, continuum-normalised and fed to gradient-boosted models. Classes are Teff bins from catalogue temperatures, which are themselves model-derived. The class is therefore a temperature class, not an MK type, and the regressors reproduce the MaStar pipeline. O and B stars are merged because O stars are nearly absent. Splits are by star.</p>
        </Panel>
        <Panel title="Galaxy classifier">
          <p className="text-sm text-mute">EfficientNet-B0 with several heads, trained on Galaxy Zoo DECaLS volunteer vote fractions. The Galaxy Zoo tree has no clean lenticular or irregular class, so the derived “S0 candidate” is a hint only. Probabilities are not calibrated, and accuracy is measured on confidently labelled galaxies. Grad-CAM highlights regions that influenced a score; it is not a proof of reasoning.</p>
        </Panel>
        <Panel title="References" className="lg:col-span-2">
          <ul className="list-disc space-y-1 pl-5 text-sm text-mute">{refs.map((r) => <li key={r}>{r}</li>)}</ul>
        </Panel>
        <Panel title="Acknowledgements" className="lg:col-span-2"><p className="text-sm text-mute">{meta.data?.gaia_acknowledgement} Galaxy Zoo data are credited to the Galaxy Zoo volunteers and the originating surveys; see the Galaxy Zoo data release papers. MIST tracks are credited as listed above.</p></Panel>
      </div>
    </>
  )
}
