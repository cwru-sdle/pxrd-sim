"""Single import point for GSAS-II across xrdkg.

Set `GSASII_PATH` to the directory containing the `GSASII` package (or the flat
source directory for older checkouts).

Version note (Bijvoet-pair averaging in non-centrosymmetric crystals):
For non-centrosymmetric structures with anomalous dispersion (f'' != 0), Friedel/Bijvoet
mates h and -h have unequal |F(h)|^2 and |F(-h)|^2, and a powder reflection superposes both
mates so its powder |F|^2 is their mean: 0.5 * (|F(h)|^2 + |F(-h)|^2). GSAS-II builds up to
v5.6.0/5823 (including build 5775 used to generate the XRDSim corpus) compute this Bijvoet
mean in `Fcsq`. Starting at commit f7f540b (2026-01-04), GSAS-II changed powder |F|^2 to
use a single mate only; use build 5775 (or another build <= 5823) to reproduce corpus results.
"""
import contextlib
import os
import sys

_path = os.environ.get("GSASII_PATH")
if _path and _path not in sys.path:
    sys.path.insert(0, _path)

# Silence GSAS-II import banners so CLI pipelines produce clean stdout
with open(os.devnull, "w") as _dn, contextlib.redirect_stdout(_dn):
    try:                                    # GSAS-II >= 2.0 (package layout)
        from GSASII import GSASIIscriptable as G2sc
        from GSASII import GSASIIpwd as G2pwd
        from GSASII import GSASIIspc as G2spc
        from GSASII import GSASIIlattice as G2lat
        from GSASII import GSASIIpath as G2path
        from GSASII import GSASIIElem as G2elem
    except ImportError:                     # older flat layout
        import GSASIIscriptable as G2sc
        import GSASIIpwd as G2pwd
        import GSASIIspc as G2spc
        import GSASIIlattice as G2lat
        import GSASIIpath as G2path
        import GSASIIElem as G2elem

    G2sc.SetPrintLevel("none")


def version():
    """Return the installed GSAS-II revision/version string, or 'unknown'."""
    for fn in ("GetVersionNumber", "getG2VersionInfo"):
        f = getattr(G2path, fn, None)
        if f:
            try:
                return str(f())
            except Exception:
                pass
    return "unknown"


@contextlib.contextmanager
def quiet():
    """Temporarily redirect stdout to /dev/null around noisy GSAS-II calls."""
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        yield
