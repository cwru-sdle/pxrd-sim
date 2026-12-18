#!/usr/bin/env python3
"""Build a standardized CIF and canonical-state YAML spec for one crystal structure.

Examples:
    python mp_spec.py --cif some.cif --id mp-149 --provenance "Materials Project mp-149"
    python mp_spec.py --mp-id mp-149   # requires mp-api and MP_API_KEY

Pipeline (each step is checked before writing the spec):
  1. ITA standardization with spglib: converts the input structure to the
     conventional cell in the ITA standard setting (b-unique monoclinic with
     cell choice 1, hexagonal axes for R-centered trigonal lattices, and origin
     choice 2 wherever two origins exist so the center of symmetry lies at the
     origin, matching GSAS-II's convention).
  2. Asymmetric-unit CIF generation: snaps DFT-relaxed coordinates onto exact
     Wyckoff positions by site-symmetry averaging and writes one uniquely
     labelled atom per Wyckoff orbit along with the space-group symbol and
     symmetry operators.
  3. Atom-for-atom GSAS-II verification: loads the written CIF into GSAS-II and
     requires GSAS-II's own symmetry expansion (GenAtom and SytSym) to
     reproduce the standardized conventional cell atom for atom. Any setting,
     origin, or symbol mismatch fails immediately here rather than silently
     producing wrong multiplicities or |F|^2 in a downstream KG.
  4. Spec generation (extending specs/mp_B_base.yaml): emits fixed reference
     nodes for the crystal system's free lattice parameters, an overall Debye
     U_iso model (from the DFT elastic tensor when available, else a 300 K
     placeholder, evaluated at the formula-mean atomic mass), and specimen
     transparency 1/mu_eff from Cromer-Liberman photoabsorption at Cu K-alpha1
     scaled by the canonical loose-powder packing fraction (0.6).

Partially occupied (disordered) structures are rejected.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Upper space-group number boundary for each of the seven crystal systems.
CRYSTAL_SYSTEM = [(2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"),
                  (167, "trigonal"), (194, "hexagonal"), (230, "cubic")]
LATTICE_CLASS = {"a": "LatticeParameterA", "b": "LatticeParameterB", "c": "LatticeParameterC",
                 "alpha": "LatticeParameterAlpha", "beta": "LatticeParameterBeta", "gamma": "LatticeParameterGamma"}
LATTICE_LABEL = {"a": "Lattice parameter a", "b": "Lattice parameter b", "c": "Lattice parameter c",
                 "alpha": "Lattice angle alpha", "beta": "Lattice angle beta", "gamma": "Lattice angle gamma"}
PACKING_FRACTION = 0.6        # canonical choice: loose powder in a flat holder
CU_KA1_KEV = 12.398419843 / 1.540593


def crystal_system(sg_number):
    for top, name in CRYSTAL_SYSTEM:
        if sg_number <= top:
            return name
    raise ValueError(sg_number)


def g2_symbol(international_full, cs):
    """Convert spglib's full H-M symbol into GSAS-II's space-separated short form.

    Examples: 'F 41/d -3 2/m' -> 'F d -3 m', 'P 63/m 2/m 2/c' -> 'P 63/m m c',
    'P 21/n 21/m 21/a' -> 'P n m a'. Monoclinic and triclinic keep the full
    symbol (e.g. 'P 1 21/c 1') so the unique axis is explicit; tetragonal and
    hexagonal keep 'n/m' on their principal axis. verify_with_gsas() confirms
    GSAS-II parses the resulting symbol to the exact same cell.
    """
    tok = re.sub(r"_(\d)", r"\1", international_full).split()
    if cs in ("monoclinic", "triclinic"):
        return " ".join(tok)
    out = [tok[0]]
    for i, t in enumerate(tok[1:]):
        if "/" in t and not (i == 0 and cs in ("tetragonal", "hexagonal")):
            t = t.split("/")[1]
        out.append(t)
    return " ".join(out)


_ORIGIN2 = None


def origin_choice_2_hall():
    """Map space-group number -> Hall number for origin choice 2.

    spglib defaults to the first Hall entry (origin choice 1), whereas GSAS-II
    uses origin choice 2 (inversion center at the origin) for the 24 space
    groups that have two origin choices.
    """
    global _ORIGIN2
    if _ORIGIN2 is None:
        import spglib
        _ORIGIN2 = {}
        for h in range(1, 531):
            t = spglib.get_spacegroup_type(h)
            if t.choice == "2":
                _ORIGIN2[t.number] = h
    return _ORIGIN2


def standardize(structure, symprec=1e-3):
    """Standardize to the ITA conventional cell (b-unique monoclinic, hexagonal
    axes for R-centered lattices, origin choice 2 for GSAS-II) and return
    (lattice, symmetrized_frac_coords, atomic_numbers, spglib_dataset).
    """
    import spglib
    cell = (structure.lattice.matrix, structure.frac_coords, [s.specie.Z for s in structure])
    ds0 = spglib.get_symmetry_dataset(cell, symprec=symprec)
    # Use origin choice 2 when available so coordinates align with GSAS-II's default origin.
    hall = origin_choice_2_hall().get(ds0.number, ds0.hall_number)
    ds1 = spglib.get_symmetry_dataset(cell, symprec=symprec, hall_number=hall)
    lat, pos, nums = ds1.std_lattice, np.mod(ds1.std_positions, 1.0), ds1.std_types
    ds = spglib.get_symmetry_dataset((lat, pos, nums), symprec=symprec, hall_number=hall)
    if ds.number != ds0.number:
        raise RuntimeError(f"space group changed on standardization: {ds0.number} -> {ds.number}")
    # The cell's operator count must match the space group's database count.
    # Extra pure translations indicate the input is a supercell (atoms repeating
    # at a fractional lattice translation); because the CIF identifies the group
    # by its symbol, GSAS-II would expand only the subcell. Reduce to primitive
    # and re-standardize once to strip supercell translations.
    n_group = len(spglib.get_symmetry_from_database(hall)["rotations"])
    if len(ds.rotations) != n_group:
        if structure_is_reduced(structure):
            raise RuntimeError(f"cell has {len(ds.rotations)} operators, space group {ds.number} has {n_group}")
        from pymatgen.core import Structure
        prim = spglib.find_primitive(cell, symprec=symprec)
        st = Structure(prim[0], [int(z) for z in prim[2]], prim[1])
        st._xrdsim_reduced = True
        return standardize(st, symprec)
    pos = symmetrize(np.array(lat), pos, ds, symprec)
    return np.array(lat), pos, np.array(nums), ds


def structure_is_reduced(structure):
    return getattr(structure, "_xrdsim_reduced", False)


def snap_fraction(x, den=48, tol=1e-9):
    """Wrap x into [0, 1) and snap to k/den if within tol (exact ITA special positions)."""
    x = float(x) % 1.0
    k = round(x * den)
    if abs(x - k / den) < tol:
        x = (k % den) / den
    return x


def symmetrize(lat, pos, ds, symprec):
    """Project every atom exactly onto its Wyckoff site by averaging its images
    under its site-symmetry stabilizer (all operators mapping the atom onto
    itself within 2 * symprec).

    DFT-relaxed coordinates sit on special positions only to within symprec;
    a coordinate 1e-4 off a 3-fold axis looks like a general position to a
    tighter reader (like GSAS-II), inflating site multiplicity and corrupting
    structure factors |F|^2.
    """
    out = np.array(pos, float).copy()
    for i, p in enumerate(out):
        acc, n = np.zeros(3), 0
        for R, t in zip(ds.rotations, ds.translations):
            q = R @ p + t
            d = q - p
            d -= np.round(d)
            if np.linalg.norm(d @ lat) < 2 * symprec:
                acc += p + d
                n += 1
        out[i] = np.mod(acc / n, 1.0)
        # Confirm every stabilizer operator now leaves the averaged site invariant.
        for R, t in zip(ds.rotations, ds.translations):
            d = R @ out[i] + t - out[i]
            d -= np.round(d)
            if np.linalg.norm(d @ lat) < 2 * symprec and np.abs(d).max() > 1e-9:
                raise RuntimeError(f"symmetrization failed for atom {i}: residual {np.abs(d).max():.2e}")
        out[i] = np.where(np.abs(out[i] - 1.0) < 1e-12, 0.0, out[i])
    return out


def cell_params(lat):
    a, b, c = (float(np.linalg.norm(v)) for v in lat)
    al = math.degrees(math.acos(np.dot(lat[1], lat[2]) / (b * c)))
    be = math.degrees(math.acos(np.dot(lat[0], lat[2]) / (a * c)))
    ga = math.degrees(math.acos(np.dot(lat[0], lat[1]) / (a * b)))
    return [a, b, c, al, be, ga]


def symop_xyz(R, t):
    """Format a 3x3 integer rotation matrix and translation vector as a CIF x,y,z string."""
    out = []
    for i in range(3):
        terms = []
        for j, ax in enumerate("xyz"):
            if R[i, j] == 1:
                terms.append(f"+{ax}")
            elif R[i, j] == -1:
                terms.append(f"-{ax}")
            elif R[i, j] != 0:
                raise ValueError("non-unit rotation element")
        s = "".join(terms).lstrip("+")
        tt = t[i] % 1.0
        if abs(tt) > 1e-6 and abs(tt - 1) > 1e-6:
            from fractions import Fraction
            s += f"+{Fraction(tt).limit_denominator(12)}"
        out.append(s)
    return ",".join(out)


def write_cif(path, name, cell, ds, pos, nums, symbol):
    """Write a minimal CIF with one uniquely labelled atom per Wyckoff orbit."""
    from pymatgen.core.periodic_table import Element
    ds2_equiv = ds.equivalent_atoms
    reps = sorted(set(int(i) for i in ds2_equiv))
    counts, rows = {}, []
    for i in reps:
        el = Element.from_Z(int(nums[i])).symbol
        counts[el] = counts.get(el, 0) + 1
        rows.append((f"{el}{counts[el]}", el, pos[i], ds.wyckoffs[i]))
    ops = [symop_xyz(R, t) for R, t in zip(ds.rotations, ds.translations)]
    with open(path, "w") as f:
        f.write(f"# written by mp_spec.py: ITA standard setting (spglib), one atom per Wyckoff orbit\n")
        f.write(f"data_{re.sub(r'[^A-Za-z0-9_]', '_', name)}\n")
        for k, v in zip(("a", "b", "c"), cell[:3]):
            f.write(f"_cell_length_{k} {v:.6f}\n")
        for k, v in zip(("alpha", "beta", "gamma"), cell[3:]):
            f.write(f"_cell_angle_{k} {v:.6f}\n")
        f.write(f"_symmetry_space_group_name_H-M '{symbol}'\n_space_group_IT_number {ds.number}\n")
        f.write("loop_\n_symmetry_equiv_pos_as_xyz\n")
        for o in ops:
            f.write(f"'{o}'\n")
        f.write("loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
                "_atom_site_fract_z\n_atom_site_occupancy\n_atom_site_adp_type\n_atom_site_U_iso_or_equiv\n"
                "_atom_site_Wyckoff_symbol\n")
        for lab, el, p, w in rows:
            # Snap coordinates within 1e-9 of k/48 (covers all ITA special-position
            # fractions: 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/16, 1/24, ...) and serialize
            # with repr() so IEEE-754 doubles round-trip identically. Truncating 1/3
            # to 15 decimals causes GSAS-II's GenAtom (which compares mod 1 without
            # periodic wrapping) to misclassify centering images on 3-fold axes in
            # R-centered lattices as duplicate atoms.
            q = [snap_fraction(x) for x in p]
            f.write(f"{lab} {el} {q[0]!r} {q[1]!r} {q[2]!r} 1.0 Uiso 0.0 {w}\n")
    return [r[0] for r in rows]


def verify_with_gsas(cif, pos, nums, workdir):
    """Verify GSAS-II expands the written CIF back to the exact standardized cell.

    Checks both site multiplicities (SytSym, which GSAS-II uses inside its
    structure-factor calculation) and full-cell atom coordinates (GenAtom)
    against the spglib standardized unit cell. Fails fast on any setting,
    origin, space-group symbol, or Wyckoff-tolerance discrepancy.
    """
    from pymatgen.core.periodic_table import Element
    from xrdkg.gsas import G2sc, G2spc, quiet
    with quiet():
        gpx = G2sc.G2Project(newgpx=os.path.join(workdir, "verify.gpx"))
        ph = gpx.add_phase(cif, phasename="v", fmthint="CIF")
    sgd = ph.data["General"]["SGData"]

    def close(p, q):
        d = np.abs(p - q) % 1.0
        d = np.minimum(d, 1 - d)
        return np.all(d < 2e-4)
    got, mult = [], {}
    for a in ph.atoms():
        xyz = np.array(a.data[a.cx:a.cx + 3], float)
        # De-duplicate GSAS-II's generated images using minimum-image periodic
        # distance: GenAtom compares coordinates mod 1 without wrapping across
        # 0/1, so images at 0.9999999999999999 and 0.0 can appear twice on
        # 3-fold axes of R-centered lattices.
        own = []
        for x in G2spc.GenAtom(xyz, sgd):
            p = np.mod(np.array(x[0], float), 1.0)
            if not any(close(p, q) for q in own):
                own.append(p)
        got += [(a.element, p) for p in own]
        # Confirm SytSym (used by GSAS-II's structure-factor engine) agrees on multiplicity.
        m = int(G2spc.SytSym(xyz, sgd)[1])
        if m != len(own):
            raise RuntimeError(f"GSAS-II site multiplicity {m} for {a.element} at {xyz} differs from its "
                               f"{len(own)} distinct images (space group {sgd['SpGrp']})")
        mult[a.element] = mult.get(a.element, 0) + m
    want = [(Element.from_Z(int(z)).symbol, p) for z, p in zip(nums, pos)]
    if len(got) != len(want):
        raise RuntimeError(f"GSAS-II expands the CIF to {len(got)} atoms, the standardized cell has {len(want)} "
                           f"(space group {sgd['SpGrp']})")
    used = [False] * len(want)
    for el, p in got:
        j = next((j for j, (e2, q) in enumerate(want) if not used[j] and e2 == el and close(p, q)), None)
        if j is None:
            raise RuntimeError(f"GSAS-II places {el} at {p}, which the standardized cell does not have "
                               f"(space group {sgd['SpGrp']}): setting or origin mismatch")
        used[j] = True
    return sgd["SpGrp"], len(got)


def transparency(structure):
    """Compute specimen transparency 1/mu_eff (cm) for a flat powder holder.

    Linear attenuation mu (1/cm) is computed from composition and crystal
    density using Cromer-Liberman photoabsorption cross sections at Cu K-alpha1
    (matching GSAS-II). Effective attenuation scales by the loose-powder
    packing fraction: mu_eff = PACKING_FRACTION * mu.
    """
    from xrdkg import physics as P
    comp = {el.symbol: float(n) for el, n in structure.composition.items()}
    rho = float(structure.density)
    mu = P.linear_attenuation_per_cm(comp, rho, CU_KA1_KEV)
    if not mu > 0:
        # GSAS-II's Cromer-Liberman tables omit photoabsorption cross sections
        # for H and He (K-shell only), leaving mu = 0 and transparency undefined.
        raise ValueError(f"no photoabsorption data for any element of {sorted(comp)} (H and He have none in "
                         "GSAS-II): specimen transparency undefined, structure not simulated")
    return 1.0 / (PACKING_FRACTION * mu), mu, rho


def debye_from_elastic(structure, elastic_voigt):
    """Compute the acoustic Debye temperature (K) from a 6x6 Voigt elastic tensor."""
    from pymatgen.analysis.elasticity import ElasticTensor
    return float(ElasticTensor.from_voigt(elastic_voigt).debye_temperature(structure))


def build(structure, mat_id, provenance, out_root, theta_d=None, theta_d_source=None, symprec=1e-3,
          workdir=None):
    """Standardize structure, write & verify CIF, and emit specs/mp/<mat_id>_B.yaml."""
    from pymatgen.core import Structure
    if not structure.is_ordered:
        raise ValueError(f"{mat_id}: partially occupied structure; the canonical corpus takes ordered structures")
    lat, pos, nums, ds = standardize(structure, symprec)
    std = Structure(lat, nums, pos)
    cell = cell_params(lat)
    sgn = int(ds.number)
    cs = crystal_system(sgn)
    import spglib
    symbol = g2_symbol(spglib.get_spacegroup_type(ds.hall_number).international_full, cs)
    os.makedirs(os.path.join(out_root, "cifs", "mp"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "specs", "mp"), exist_ok=True)
    cif_rel = f"cifs/mp/{mat_id}.cif"
    labels = write_cif(os.path.join(out_root, cif_rel), mat_id, cell, ds, pos, nums, symbol)

    # Isolate GSAS-II scratch files per material so parallel workers never clobber verify.gpx.
    own_workdir = workdir is None
    workdir = workdir or os.path.join(out_root, "specs", "mp", "_verify", mat_id)
    os.makedirs(workdir, exist_ok=True)
    try:
        g2_sg, n_atoms = verify_with_gsas(os.path.join(out_root, cif_rel), pos, nums, workdir)
    finally:
        if own_workdir:
            import shutil
            shutil.rmtree(workdir, ignore_errors=True)

    from xrdkg import physics as P
    axes = P.lattice_axes(cs)                       # free cell parameters in ITA standard setting
    idx = {"a": 0, "b": 1, "c": 2, "alpha": 3, "beta": 4, "gamma": 5}
    nodes = {}
    for ax in axes:
        unit = "deg" if ax in ("alpha", "beta", "gamma") else "angstrom"
        nodes[f"{ax}_ref"] = {"kind": "fixed", "value": round(cell[idx[ax]], 6), "unit": unit, "role": "parameter",
                              "source": f"{provenance}; ITA-standard conventional cell (spglib, symprec {symprec}); "
                                        "static-lattice value, not corrected to room temperature"}
    for ax in axes:
        nodes[f"lat_{ax}"] = {"kind": "lattice", "reference": f"{ax}_ref",
                              "unit": "deg" if ax in ("alpha", "beta", "gamma") else "angstrom",
                              "role": "cause", "class": f"xrdsim:{LATTICE_CLASS[ax]}", "label": LATTICE_LABEL[ax],
                              "steps": []}

    # Overall Debye U_iso shared across all sites: uses formula-mean atomic mass,
    # theta_D (from DFT elastic tensor if available, else 300 K default),
    # ambient temperature T_C (defined in mp_B_base.yaml), and zero static disorder.
    mass = float(std.composition.weight) / len(std)
    if theta_d is None:
        theta_d, theta_d_source = 300.0, "fallback default (300 K; no DFT elastic tensor in Materials Project for this entry)"
    nodes["thetaD"] = {"kind": "fixed", "value": round(float(theta_d), 3), "unit": "K", "role": "parameter",
                       "source": theta_d_source}
    nodes["u_static"] = {"kind": "fixed", "value": 0.0, "unit": "angstrom2", "role": "parameter",
                         "source": "canonical choice: no static displacement"}
    nodes["u_iso"] = {"kind": "debye", "T": "T_C", "theta_D": "thetaD", "static": "u_static",
                      "mass_amu": round(mass, 4), "causes": ["T_C"], "params": ["thetaD", "u_static"],
                      "unit": "angstrom2", "role": "cause", "class": "xrdsim:IsotropicADP",
                      "label": "Overall U_iso (all sites)", "law": "xrdsim:DebyeModel",
                      "note": f"single overall Debye model at the formula-mean atomic mass ({std.composition.reduced_formula}: "
                              f"{float(std.composition.weight):.3f}/{len(std)} per atom in the cell)"}

    # Specimen transparency 1/mu_eff (cm) for the flat-plate Bragg-Brentano geometry.
    inv_mu, mu, rho = transparency(std)
    nodes["transp"] = {"kind": "fixed", "value": float(f"{inv_mu:.6g}"), "unit": "cm", "role": "cause",
                       "class": "xrdsim:SpecimenTransparency", "label": "Specimen transparency (1 / mu_eff)",
                       "source": f"computed: 1/(f mu), mu = {mu:.4g} /cm (composition, density {rho:.4f} g/cm3, "
                                 f"Cromer-Liberman photoabsorption at Cu K-alpha1), packing fraction f = {PACKING_FRACTION} "
                                 "(canonical choice); infinitely thick specimen"}
    key = re.sub(r"[^A-Za-z0-9]", "", std.composition.reduced_formula)
    phase = {"key": key, "label": f"{std.composition.reduced_formula} ({mat_id})", "cif": cif_rel,
             "space_group": {"number": sgn, "symbol": ds.international},
             "crystal_system": cs, "cell": {ax: f"lat_{ax}" for ax in axes},
             "size": {"model": "isotropic", "iso_um": "size_um", "lgmix": "size_mx"},
             "strain": {"model": "isotropic", "iso": "mustrain", "lgmix": "mustrain_mx"},
             "uiso": {lab: "u_iso" for lab in labels}, "occupancy": None, "texture": None, "phase_scale": 1.0}
    spec = {"extends": "../mp_B_base.yaml", "root": "../..", "configuration": f"{mat_id}_B",
            "system": mat_id, "description": f"{std.composition.reduced_formula} ({mat_id}), canonical state, "
                                             "laboratory Bragg-Brentano Cu K-alpha (LaB6-calibrated)",
            "material": {"id": mat_id, "provenance": provenance, "formula": std.composition.reduced_formula,
                         "space_group_gsas": g2_sg, "atoms_in_cell": n_atoms, "density_g_cm3": round(rho, 5)},
            "phases": [phase], "nodes": nodes}
    import yaml
    path = os.path.join(out_root, "specs", "mp", f"{mat_id}_B.yaml")
    with open(path, "w") as f:
        f.write(f"# written by mp_spec.py for {mat_id}; see specs/mp_B_base.yaml for the canonical state\n")
        yaml.safe_dump(spec, f, sort_keys=False, width=200)
    return path


def from_mp(mp_id, api_key=None):
    """Fetch structure, provenance, and optional elastic-tensor theta_D via mp-api.

    Requires `pip install mp-api` and MP_API_KEY in the environment.
    """
    from mp_api.client import MPRester
    with MPRester(api_key or os.environ.get("MP_API_KEY")) as mpr:
        doc = mpr.materials.summary.search(material_ids=[mp_id], fields=[
            "material_id", "structure", "formula_pretty", "energy_above_hull", "database_IDs"])[0]
        prov = (f"Materials Project {mp_id} ({doc.formula_pretty}), relaxed structure as served by MP "
                f"(E_hull {doc.energy_above_hull:.3f} eV/atom)")
        theta, src = None, None
        try:
            el = mpr.materials.elasticity.search(material_ids=[mp_id])
            if el and getattr(el[0], "elastic_tensor", None) is not None:
                C = np.array(el[0].elastic_tensor.ieee_format)
                theta = debye_from_elastic(doc.structure, C)
                src = f"Debye temperature from the MP elastic tensor of {mp_id} (pymatgen ElasticTensor.debye_temperature)"
        except Exception:
            pass
    return doc.structure, prov, theta, src


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cif")
    g.add_argument("--mp-id")
    ap.add_argument("--id", help="material id used for file names (with --cif)")
    ap.add_argument("--provenance", default="local CIF")
    ap.add_argument("--theta-d", type=float)
    ap.add_argument("--theta-d-source")
    ap.add_argument("--symprec", type=float, default=1e-3)
    ap.add_argument("--out-root", default=ROOT)
    a = ap.parse_args()
    if a.mp_id:
        s, prov, th, src = from_mp(a.mp_id)
        mid = a.mp_id
    else:
        from pymatgen.core import Structure
        s, prov, th, src = Structure.from_file(a.cif), a.provenance, a.theta_d, a.theta_d_source
        mid = a.id or os.path.splitext(os.path.basename(a.cif))[0]
    print(build(s, mid, prov, a.out_root, th if a.theta_d is None else a.theta_d,
                src if a.theta_d is None else (a.theta_d_source or "given"), a.symprec))


if __name__ == "__main__":
    main()
