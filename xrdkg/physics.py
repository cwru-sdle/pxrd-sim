"""Crystallographic and X-ray powder diffraction physics mirroring GSAS-II.

Unit conventions used throughout this module:
- Scattering angles (2theta, theta, azimuth): degrees unless noted otherwise.
- Wavelengths (lam) and d-spacings (d): angstroms (A).
- Momentum transfer Q = 4*pi*sin(theta)/lam and s = sin(theta)/lam: 1/A.
- GSAS-II CW peak widths: Gaussian variance `sig` in centideg^2,
  Lorentzian FWHM `gam` in centideg (1 centideg = 0.01 deg).
"""
import math

import numpy as np

ATELN2 = 8.0 * math.log(2.0)        # relates Gaussian variance to FWHM: FWHM_G^2 = (8 ln 2) * sigma^2
H_PLANCK = 6.62607015e-34           # J s
K_B = 1.380649e-23                  # J / K
AMU = 1.66053906660e-27             # kg
HC_KEV_A = 12.398419843             # h*c in keV * A (E[keV] = HC_KEV_A / lambda[A])


def sind(x): return np.sin(np.radians(x))
def cosd(x): return np.cos(np.radians(x))
def tand(x): return np.tan(np.radians(x))


def q_of_tth(tth, lam):
    """Scattering vector magnitude Q = 4*pi*sin(theta)/lambda (1/A) from 2theta (deg)."""
    return 4.0 * math.pi * math.sin(math.radians(tth / 2.0)) / lam


def tth_of_d(d, lam):
    """Bragg angle 2theta (deg) from interplanar spacing d (A) and wavelength lam (A)."""
    return 2.0 * math.degrees(math.asin(lam / (2.0 * d)))


def dq_per_deg(tth, lam):
    """Jacobian dQ / d(2theta) in (1/A)/deg, with 2theta in degrees."""
    return (2.0 * math.pi / lam) * math.cos(math.radians(tth / 2.0)) * math.pi / 180.0


def energy_kev(lam):
    """Photon energy (keV) for wavelength lam (A)."""
    return HC_KEV_A / lam


# Lattice geometry and metric constraints

AXES = ("a", "b", "c", "alpha", "beta", "gamma")
CRYSTAL_SYSTEMS = ("cubic", "tetragonal", "orthorhombic", "hexagonal", "trigonal", "monoclinic", "triclinic")


def lattice_axes(crystal_system, setting=None, unique_axis="b"):
    """Independent cell parameters for a crystal system in GSAS-II's setting conventions.

    - trigonal: hexagonal axes (a, c; gamma = 120 deg) or rhombohedral axes (a, alpha).
    - monoclinic: a, b, c plus the single non-90 deg angle for `unique_axis`.
    - triclinic: all six parameters.
    """
    cs = crystal_system
    if cs == "cubic":
        return ("a",)
    if cs in ("tetragonal", "hexagonal"):
        return ("a", "c")
    if cs == "trigonal":
        return ("a", "alpha") if setting == "rhombohedral" else ("a", "c")
    if cs == "orthorhombic":
        return ("a", "b", "c")
    if cs == "monoclinic":
        return ("a", "b", "c", {"a": "alpha", "b": "beta", "c": "gamma"}[unique_axis])
    if cs == "triclinic":
        return AXES
    raise ValueError(f"unknown crystal system {cs!r}")


def full_cell(crystal_system, vals, setting=None, unique_axis="b"):
    """Expand independent cell parameters `vals` into (a, b, c, alpha, beta, gamma)
    while enforcing the metric constraints of the crystal system and setting."""
    cs = crystal_system
    need = lattice_axes(cs, setting, unique_axis)
    missing = [ax for ax in need if ax not in vals]
    if missing:
        raise ValueError(f"{cs} ({setting or unique_axis}) cell needs {missing}")
    extra = [ax for ax in vals if ax not in need]
    if extra:
        raise ValueError(f"{cs} ({setting or unique_axis}) cell has no free parameter {extra}")
    a = float(vals["a"])
    if cs == "cubic":
        return [a, a, a, 90.0, 90.0, 90.0]
    if cs == "tetragonal":
        return [a, a, float(vals["c"]), 90.0, 90.0, 90.0]
    if cs == "hexagonal" or (cs == "trigonal" and setting != "rhombohedral"):
        return [a, a, float(vals["c"]), 90.0, 90.0, 120.0]
    if cs == "trigonal":
        al = float(vals["alpha"])
        return [a, a, a, al, al, al]
    if cs == "orthorhombic":
        return [a, float(vals["b"]), float(vals["c"]), 90.0, 90.0, 90.0]
    if cs == "monoclinic":
        ang = {"alpha": 90.0, "beta": 90.0, "gamma": 90.0}
        k = {"a": "alpha", "b": "beta", "c": "gamma"}[unique_axis]
        ang[k] = float(vals[k])
        return [a, float(vals["b"]), float(vals["c"]), ang["alpha"], ang["beta"], ang["gamma"]]
    return [float(vals[ax]) for ax in AXES]


def constrained_cell(cell, axvals, crystal_system, setting=None, unique_axis="b"):
    """Return a copy of `cell` with independent parameters in `axvals` updated
    and symmetry-dependent parameters coupled accordingly."""
    need = lattice_axes(crystal_system, setting, unique_axis)
    vals = {ax: cell[AXES.index(ax)] for ax in need}
    vals.update(axvals)
    return full_cell(crystal_system, vals, setting, unique_axis)


def cell_A(cell):
    """Reciprocal metric tensor components A = (G*11, G*22, G*33, 2G*12, 2G*13, 2G*23)
    via GSAS-II G2lat.cell2A, where 1/d^2 = h^T G* h."""
    from .gsas import G2lat
    return G2lat.cell2A(list(cell))


def d_of_hkl(hkl, cell):
    """Interplanar spacing d(hkl) in A from reciprocal metric tensor."""
    from .gsas import G2lat
    return 1.0 / math.sqrt(G2lat.calc_rDsq(np.array(hkl, float), cell_A(cell)))


def cell_volume(cell):
    """Unit-cell volume in A^3."""
    from .gsas import G2lat
    return float(G2lat.calc_V(cell_A(cell)))


# Peak positions in Bragg-Brentano geometry (mirrors GSASIIstrMath.GetReflPos, CW).
# Note: GSAS-II adds the zero-point error first (posz = 2theta_Bragg + Zero) and evaluates
# both the sample-displacement and specimen-transparency shifts at posz.

def bb_displacement_shift(tth_bragg, shift_um, radius_mm):
    """Bragg-Brentano sample-displacement shift in deg 2theta.

    In radians, delta(2theta) = -2 * s * cos(theta) / R. With displacement `shift_um`
    in micrometers (1e-3 mm) and goniometer radius `radius_mm` in mm, converting to
    degrees (180/pi) gives -const * 4 * shift_um * cos(theta), where const = 0.09 / (pi * R).
    """
    const = 9.0e-2 / (math.pi * radius_mm)
    return -const * 4.0 * shift_um * math.cos(math.radians(tth_bragg / 2.0))


def bb_transparency_shift(tth_bragg, transparency, radius_mm):
    """Bragg-Brentano specimen-transparency shift in deg 2theta as computed by GSAS-II:
    -const * Transparency * 100 * sin(2theta), where `transparency` is in GSAS-II's
    internal parameter units (see TRANSPARENCY_G2_PER_CM).
    """
    const = 9.0e-2 / (math.pi * radius_mm)
    return -const * transparency * 100.0 * math.sin(math.radians(tth_bragg))


# GSAS-II labels its Transparency parameter "1/mu_eff, cm", yet its formula
# -0.09/(pi*R_mm) * T * 100 * sin(2theta) [deg] matches the physical shift
# -sin(2theta) / (2 * mu_eff * R) [rad] only when T = 100 * (1/mu_eff in cm).
# Specs and the KG store physical 1/mu_eff (cm); multiply by 100 when writing to GSAS-II.
TRANSPARENCY_G2_PER_CM = 100.0


def transparency_shift_physical(tth_bragg, inv_mu_cm, radius_mm):
    """Specimen-transparency peak shift in deg 2theta: -sin(2theta) / (2 * mu_eff * R),
    with inv_mu_cm = 1/mu_eff in cm and radius_mm converted to cm via / 10."""
    return -math.degrees(math.sin(math.radians(tth_bragg)) * inv_mu_cm / (2.0 * radius_mm / 10.0))


# GSAS-II microstrain mu (Mustrain;i, reported as "delta Q/Q x 1e6") obeys
# FWHM(2theta) = 1e-6 * mu * tan(theta) rad. From Bragg's law,
# FWHM(2theta) = 2 * tan(theta) * FWHM(delta d / d), so the lattice-strain FWHM is
# 0.5e-6 * mu, whereas 1e-6 * mu is the Stokes-Wilson apparent strain eta.
def strain_fwhm_from_g2(mu):
    return 0.5e-6 * mu


def apparent_strain_from_g2(mu):
    return 1e-6 * mu


# GSAS-II crystallite size (Size;i, in um) defines FWHM(2theta) = lambda / (D cos theta) rad,
# i.e. the Scherrer apparent size with shape constant K = 1 on the FWHM (not a sphere
# diameter; for monodisperse spheres D_sphere is roughly 1.07-1.33 times D).


def shapley(players, f):
    """Exact Shapley attribution of f(all) - f(none) across `players`.

    Order-independent and additive; `f` maps a frozenset of player keys to a scalar.
    """
    n = len(players)
    phi = {p: 0.0 for p in players}
    cache = {}

    def F(S):
        if S not in cache:
            cache[S] = f(S)
        return cache[S]
    import itertools as _it
    for p in players:
        others = [q for q in players if q != p]
        for r in range(len(others) + 1):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for S in _it.combinations(others, r):
                S = frozenset(S)
                phi[p] += w * (F(S | {p}) - F(S))
    return phi


def fibonacci_directions(n=2000):
    """Approximately uniform unit vectors on the sphere via a golden-angle Fibonacci spiral."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def stephens_min(coeffs, SGData, dirs=None):
    """Minimum of the Stephens anisotropic strain quartic sum_i S_i * term_i(h) / |h|^4
    over unit directions. Because the quartic represents a strain variance, it must stay
    strictly positive in every crystallographic direction, not just for reflections in range."""
    from .gsas import G2spc
    dirs = fibonacci_directions() if dirs is None else dirs
    vals = []
    for h in dirs:
        terms = G2spc.MustrainCoeff(h, SGData)
        vals.append(sum(c * t for c, t in zip(coeffs, terms)) / float(np.dot(h, h)) ** 2)
    return float(np.min(vals))


SHL_FLOOR = 0.002   # Finger-Cox-Jephcoat axial divergence floor in GSASIIstrMath.getPowderProfile


def effective_shl(shl):
    """Effective (S + H)/L axial-divergence parameter after applying GSAS-II's floor."""
    return max(shl, SHL_FLOOR)


def ka2_position(tth, lam1, lam2):
    """K-alpha2 reflection position (deg 2theta) from K-alpha1 position `tth`
    (GSASIIstrMath.getPowderProfile): pos2 = pos1 + (2*(lam2 - lam1)/lam1) * tan(theta)
    converted to degrees via 360/pi = 2 * 180/pi."""
    lam_ratio = 360.0 * (lam2 - lam1) / (math.pi * lam1)
    return tth + lam_ratio * math.tan(math.radians(tth / 2.0))


# Peak widths (mirrors GSASIIstrMath.GetSampleSigGam and GetReflSigGamCW)

def instrument_sig_gam(tth, U, V, W, X, Y, Z=0.0):
    """Instrument broadening at 2theta (deg) in GSAS-II CW units.

    Returns (sig, gam):
      sig = U tan^2(theta) + V tan(theta) + W     [Caglioti Gaussian variance, centideg^2]
      gam = X / cos(theta) + Y tan(theta) + Z     [Lorentzian FWHM, centideg]
    """
    t = math.tan(math.radians(tth / 2.0))
    c = math.cos(math.radians(tth / 2.0))
    return U * t * t + V * t + W, X / c + Y * t + Z


def size_fwhm_cdeg(tth, lam, hkl, size, G=None):
    """Crystallite-size broadening Sgam (centideg FWHM).

    With lam in A (1e-4 um) and D in um, (lam/D) in centideg is (18000/pi)*1e-4 = 1.8/pi.
    `size` is a dict with keys model ('isotropic' or 'uniaxial'), iso_um, axial_um, axis.
    """
    c = math.cos(math.radians(tth / 2.0))
    if size["model"] == "isotropic":
        return 1.8 * lam / (math.pi * size["iso_um"] * c)
    if size["model"] == "uniaxial":
        from .gsas import G2lat
        cosP, sinP = G2lat.CosSinAngle(np.array(hkl, float), np.array(size["axis"], float), G)
        si, sa = size["iso_um"], size["axial_um"]
        S = (1.8 * lam / math.pi) / (si * sa * c)
        return S * math.sqrt((sinP * sa) ** 2 + (cosP * si) ** 2)
    raise ValueError(size["model"])


def strain_fwhm_cdeg(tth, d, hkl, strain, SGData=None, G=None):
    """Microstrain broadening Mgam (centideg FWHM).

    With GSAS-II microstrain in units of 1e-6, (1e-6 * 18000 / pi) = 0.018 / pi converts
    radians to centidegrees. Supports isotropic, uniaxial, and generalized (Stephens) models.
    """
    t = math.tan(math.radians(tth / 2.0))
    if strain["model"] == "isotropic":
        return 0.018 * strain["iso"] * t / math.pi
    if strain["model"] == "uniaxial":
        from .gsas import G2lat
        cosP, sinP = G2lat.CosSinAngle(np.array(hkl, float), np.array(strain["axis"], float), G)
        si, sa = strain["iso"], strain["axial"]
        return 0.018 * si * sa * t / (math.pi * math.sqrt((si * cosP) ** 2 + (sa * sinP) ** 2))
    if strain["model"] == "generalized":
        from .gsas import G2spc
        terms = G2spc.MustrainCoeff(np.array(hkl, float), SGData)
        s = float(sum(c * m for c, m in zip(strain["coeffs"], terms)))
        if s < 0:      # never clamp silently: a negative strain variance is unphysical
            raise ValueError(f"Stephens strain quartic negative at {hkl}: {s}")
        return 0.018 * d * d * t * math.sqrt(s) / math.pi
    raise ValueError(strain["model"])


def split_lgmix(fwhm_cdeg, mx):
    """Partition one sample broadening FWHM (centideg) using Lorentzian mixing fraction `mx`
    into (Gaussian variance in centideg^2, Lorentzian FWHM in centideg)."""
    return (fwhm_cdeg * (1.0 - mx)) ** 2 / ATELN2, fwhm_cdeg * mx


def tch(fwhm_g, fwhm_l):
    """Thompson-Cox-Hastings pseudo-Voigt total FWHM and mixing parameter eta
    (mirrors GSASIIpwd.getgamFW). `fwhm_g` and `fwhm_l` must share the same angle unit."""
    g, l = fwhm_g, fwhm_l
    f = (g**5 + 2.69269 * g**4 * l + 2.42843 * g**3 * l**2 + 4.47163 * g**2 * l**3
         + 0.07842 * g * l**4 + l**5) ** 0.2
    r = l / max(f, 1e-12)
    return f, min(max(1.36603 * r - 0.47719 * r * r + 0.11116 * r**3, 0.0), 1.0)


def sig_to_fwhm_deg(sig_cdeg2):
    """Convert GSAS-II Gaussian variance (centideg^2) to Gaussian FWHM (deg)."""
    return math.sqrt(ATELN2 * max(sig_cdeg2, 0.0)) / 100.0


# Intensity factors (mirrors GSASIIstrMath.GetIntensityCorr and getPowderProfile)

def lorentz(tth):
    """Powder-diffraction Lorentz factor 1 / (2 * sin^2(theta) * cos(theta))."""
    th = math.radians(tth / 2.0)
    return 1.0 / (2.0 * math.sin(th) ** 2 * math.cos(th))


def polarization_array(tth, pola, azm=0.0):
    """Vectorized X-ray polarization factor for polarization fraction `pola`
    (0.5 for an unpolarized tube beam) and detector azimuth `azm` (deg)."""
    c2, s2 = np.cos(np.radians(azm)) ** 2, np.sin(np.radians(azm)) ** 2
    return ((1 - pola) * c2 + pola * s2) * np.cos(np.radians(tth)) ** 2 + (1 - pola) * s2 + pola * c2


def polarization(tth, pola, azm=0.0):
    """Scalar X-ray polarization factor at 2theta (deg)."""
    c2, s2 = math.cos(math.radians(azm)) ** 2, math.sin(math.radians(azm)) ** 2
    return (((1 - pola) * c2 + pola * s2) * math.cos(math.radians(tth)) ** 2
            + (1 - pola) * s2 + pola * c2)


# Debye model for isotropic atomic displacement U_iso

def _phi(x):
    """First Debye integral phi(x) = (1/x) * integral_0^x [t / (exp(t) - 1)] dt."""
    if x < 1e-6:
        return 1.0
    t = np.linspace(1e-9, x, 2001)
    _trap = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz
    return float(_trap(t / np.expm1(t), t) / x)


def debye_uiso(T_K, theta_D, mass_amu):
    """Harmonic isotropic displacement parameter U_iso (A^2) for an atom in a Debye solid.

    B = (6 h^2 T) / (m k_B theta_D^2) * [phi(x) + x/4], where x = theta_D / T.
    phi(x) is the thermal phonon contribution and x/4 is zero-point motion.
    Multiplies by 1e20 to convert m^2 to A^2, then divides by 8*pi^2 for U_iso = B / (8*pi^2).
    """
    x = theta_D / T_K
    m = mass_amu * AMU
    B = 6.0 * H_PLANCK**2 * T_K / (m * K_B * theta_D**2) * (_phi(x) + x / 4.0)
    return B * 1e20 / (8.0 * math.pi**2)


# X-ray fluorescence excitation and air attenuation

HARTREE_KEV = 0.0272113862        # GSAS-II orbital binding energies ('BB') are stored in Hartree
# Strong K and L3/L2 diagram lines as (vacancy_shell, filling_shell, line_name)
_LINES = [("1S1/2", "2P3/2", "Ka1"), ("1S1/2", "2P1/2", "Ka2"), ("1S1/2", "3P3/2", "Kb1"),
          ("2P3/2", "3D5/2", "La1"), ("2P1/2", "3D3/2", "Lb1")]


def binding_energies_kev(element):
    """Orbital binding energies (keV) from GSAS-II's Cromer-Liberman tables.
    Raises KeyError if data are missing so no element is silently treated as non-fluorescing."""
    from .gsas import G2elem
    orbs = G2elem.GetXsectionCoeff(element)
    if not orbs:
        raise KeyError(f"no orbital data for {element!r}")
    return {o["OrbName"]: o["BB"] * HARTREE_KEV for o in orbs}


# Dry air near sea level (NIST): mass fractions and density at 20 C, 101.325 kPa
AIR_MASS_FRACTIONS = {"N": 0.755268, "O": 0.231781, "Ar": 0.012827}
AIR_DENSITY_G_CM3 = 1.20479e-3
AVOGADRO = 6.02214076e23
FLUORESCENCE_MIN_AIR_TRANSMISSION = 0.01


def photoabsorption_cm2_per_g(element, e_kev):
    """Photoelectric mass absorption coefficient mu/rho (cm^2/g) from GSAS-II's
    Cromer-Liberman cross sections (FPcalc returns barns/atom; 1 barn = 1e-24 cm^2)."""
    from .gsas import G2elem
    mu_barn = G2elem.FPcalc(G2elem.GetXsectionCoeff(element), e_kev)[2]
    return mu_barn * 1e-24 * AVOGADRO / G2elem.GetAtomInfo(element)["Mass"]


def air_transmission(e_kev, path_mm):
    """Fraction of photons of energy `e_kev` transmitted through `path_mm` of dry air.
    Uses photoabsorption only (scattering attenuation is < 0.3 cm^2/g, under 1% error
    for paths up to 1 m above 10 keV, while photoabsorption dominates below 10 keV)."""
    mu = AIR_DENSITY_G_CM3 * sum(w * photoabsorption_cm2_per_g(el, e_kev) for el, w in AIR_MASS_FRACTIONS.items())
    return math.exp(-mu * path_mm / 10.0)


def linear_attenuation_per_cm(composition, density_g_cm3, e_kev):
    """Photoelectric linear attenuation coefficient mu (1/cm) of a compound from
    `composition` ({element: atoms per formula/cell}) and `density_g_cm3`:
    mu = rho * sum_i w_i (mu/rho)_i using Cromer-Liberman photoelectric cross sections."""
    from .gsas import G2elem
    mass = {el: n * G2elem.GetAtomInfo(el)["Mass"] for el, n in composition.items()}
    tot = sum(mass.values())
    return density_g_cm3 * sum(m / tot * photoabsorption_cm2_per_g(el, e_kev) for el, m in mass.items())


# H and He have only a K shell, so none of the K/L diagram lines in _LINES exist
# (and GSAS-II's Cromer-Liberman tables omit them for the same reason).
NO_CHARACTERISTIC_LINES = {"H", "He"}


def fluorescence_lines(elements, e_incident_kev, detect_min_kev, air_path_mm):
    """Evaluate strong K/L characteristic lines for each element in the specimen.

    Each line record states:
      ionized          incident photon energy exceeds the vacancy shell binding energy (edge)
      line_kev         binding-energy difference between vacancy and filling shells
      air_transmission transmission across `air_path_mm` of dry air to the detector
      counted          ionized, air transmission >= 1%, and line energy >= `detect_min_kev`

    Non-ionized lines are still returned so the KG can record why they are not excited.
    """
    out = []
    for el in elements:
        if el in NO_CHARACTERISTIC_LINES:     # only a K shell: no line of _LINES can exist
            continue
        be = binding_energies_kev(el)
        for vac, fill, name in _LINES:
            if vac in be and fill in be:
                e_line = be[vac] - be[fill]
                ionized = bool(e_incident_kev > be[vac])
                t_air = air_transmission(e_line, air_path_mm)
                above = bool(e_line >= detect_min_kev)
                out.append({"element": el, "line": name, "vacancy_shell": vac, "edge_kev": be[vac],
                            "line_kev": e_line, "ionized": ionized, "air_transmission": t_air,
                            "above_threshold": above,
                            "counted": bool(ionized and above and t_air >= FLUORESCENCE_MIN_AIR_TRANSMISSION)})
    return out


# Tabulated atomic scattering factors (from GSAS-II)

ATOMIC_Z = {}


def atomic_number(element):
    """Atomic number Z cached from GSAS-II's element table."""
    from .gsas import G2elem
    if element not in ATOMIC_Z:
        ATOMIC_Z[element] = int(G2elem.GetAtomInfo(element)["Z"])
    return ATOMIC_Z[element]


def f0(element, s):
    """Cromer-Mann 4-Gaussian elastic atomic form factor f0(s), with s = sin(theta)/lambda (1/A)."""
    from .gsas import G2elem
    ff = [c for c in G2elem.GetFormFactorCoeff(element) if c["Symbol"].upper() == element.upper()][0]
    s2 = np.asarray(s) ** 2
    return ff["fc"] + sum(ff["fa"][i] * np.exp(-ff["fb"][i] * s2) for i in range(4))


def fprime(element, lam):
    """Anomalous dispersion corrections (f', f'') at wavelength `lam` (A) via Cromer-Liberman."""
    from .gsas import G2elem
    fp, fpp, _ = G2elem.FPcalc(G2elem.GetXsectionCoeff(element), HC_KEV_A / lam)
    return fp, fpp


# Diffuse scattering on GSAS-II's absolute Bragg scale
#
# In GSAS-II, y_Bragg(2theta) = sum_hkl Icorr * |F|^2 * profile(2theta), where `profile` has
# unit area per CENTIdegree and Icorr = S * m * P / (V * 2 sin^2(theta) cos(theta)).
# In kinematic powder theory (point detector, fixed slit height), the Bragg integrated power
# scales as K * lam^3 * m * |F|^2 * P / (16 pi V sin^2(theta) cos(theta)), while diffuse power
# per radian of 2theta per unit cell scales as K * I_eu * P. Equating the Bragg prefactors fixes
# K and maps diffuse intensity I_eu (electron units/cell) into GSAS-II pattern units as:
#   y_diffuse = (DIFFUSE_SCALE / lam^3) * phase_scale * I_eu * P
# where DIFFUSE_SCALE = 8*pi^2 / 18000 (the 18000/pi converts radians to centidegrees).
# Checked against the Q-shell sum rule: Bragg integral at U=0 matches self-scattering integral.
DIFFUSE_SCALE = 8.0 * math.pi ** 2 / 18000.0
COMPTON_A = 0.0242631                         # electron Compton wavelength h / (m_e c) in A


def composition_per_cell(atoms):
    """Aggregate (element, site_multiplicity, occupancy) tuples into {element: count per cell}."""
    out = {}
    for el, mult, occ in atoms:
        out[el] = out.get(el, 0.0) + mult * occ
    return out


def incoherent_per_cell(tth, lam, comp):
    """Compton (incoherent) scattering per unit cell in electron units.

    Uses the independent-electron approximation S(s) = Z * [1 - (f0(s)/Z)^2]
    multiplied by the Breit-Dirac recoil factor (lam / lam_c)^2, where
    lam_c = lam + (h / m_e c) * (1 - cos 2theta).
    """
    s = np.sin(np.radians(tth / 2.0)) / lam
    lam_c = lam + COMPTON_A * (1.0 - np.cos(np.radians(tth)))
    bd = (lam / lam_c) ** 2
    tot = np.zeros_like(tth, dtype=float)
    for el, n in comp.items():
        Z = atomic_number(el)
        tot += n * Z * (1.0 - (f0(el, s) / Z) ** 2)
    return tot * bd


def tds_per_cell(tth, lam, sites):
    """First-order thermal diffuse scattering (TDS) per unit cell in the Einstein
    (uncorrelated vibration) approximation:
      sum_j n_j * |f_j(s)|^2 * (1 - exp(-2 M_j)),  with 2 M_j = 16 * pi^2 * U_j * s^2.

    This equals the coherent intensity removed from the Bragg peaks by the Debye-Waller
    factor, redistributed smoothly across 2theta. `sites` yields (element, count_per_cell, U_iso).
    """
    s = np.sin(np.radians(tth / 2.0)) / lam
    tot = np.zeros_like(tth, dtype=float)
    for el, n, U in sites:
        fp, fpp = fprime(el, lam)
        f2 = (f0(el, s) + fp) ** 2 + fpp ** 2
        tot += n * f2 * (1.0 - np.exp(-16.0 * math.pi ** 2 * U * s * s))
    return tot


def self_scattering_per_cell(tth, lam, sites):
    """Coherent independent-atom self scattering sum_j n_j |f_j(s)|^2 (no thermal damping).
    Its Q-shell integral matches the static (U = 0) Bragg intensity for sum-rule validation."""
    s = np.sin(np.radians(tth / 2.0)) / lam
    tot = np.zeros_like(tth, dtype=float)
    for el, n, _U in sites:
        fp, fpp = fprime(el, lam)
        tot += n * ((f0(el, s) + fp) ** 2 + fpp ** 2)
    return tot


# Instrument and sample-environment background shape functions.
# Defined as functions of absolute 2theta or Q with normalization fixed by the curve itself
# rather than the scan window.

def bkg_air(tth, width_deg):
    """Low-angle primary-beam air scatter: phenomenological exponential exp(-2theta / width_deg),
    normalized to 1 at 2theta = 0."""
    return np.exp(-np.asarray(tth) / width_deg)


def amorphous_debye(tth, lam, R, U, elements=("Si", "O", "O")):
    """Amorphous holder or capillary scattering via independent-atom self scattering plus one
    Debye pair term: <f^2>(Q) * [1 + (sin(QR)/(QR)) * exp(-U Q^2)].

    Defaults to silica glass (SiO2) with nearest-neighbor distance R (A). Normalized to its
    global maximum over Q in (0, 25] 1/A so the amplitude is independent of scan range.
    """
    def curve(Q):
        s = Q / (4 * np.pi)
        f2 = np.mean([f0(el, s) ** 2 for el in elements], axis=0)
        return f2 * (1.0 + np.sinc(Q * R / np.pi) * np.exp(-U * Q * Q))
    Qref = np.linspace(0.05, 25.0, 5000)
    norm = float(curve(Qref).max())
    Q = 4.0 * np.pi * np.sin(np.radians(np.asarray(tth) / 2.0)) / lam
    return curve(Q) / norm


def bkg_flat(tth):
    """Angle-independent unit baseline (used for isotropic fluorescence)."""
    return np.ones_like(tth, dtype=float)


# Caglioti and Lorentzian parameter inversion from anchor points

def solve_UVW(tth_pts, sig_pts):
    """Solve for Caglioti (U, V, W) such that U tan^2(theta) + V tan(theta) + W = sig
    at three 2theta anchor angles."""
    t = np.tan(np.radians(np.asarray(tth_pts) / 2.0))
    M = np.stack([t * t, t, np.ones_like(t)], axis=1)
    return [float(v) for v in np.linalg.solve(M, np.asarray(sig_pts, float))]


def solve_XY(tth_pts, gam_pts):
    """Solve for Lorentzian (X, Y) such that X / cos(theta) + Y tan(theta) = gam
    at two 2theta anchor angles."""
    th = np.radians(np.asarray(tth_pts) / 2.0)
    M = np.stack([1.0 / np.cos(th), np.tan(th)], axis=1)
    return [float(v) for v in np.linalg.solve(M, np.asarray(gam_pts, float))]
