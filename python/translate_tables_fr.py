"""Builds report/generated_fr/ (French tables and macros) from report/generated/.
Same numbers, translated labels and decimal commas. Run after make_report_tables.py."""
import os, re, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "report", "generated"), os.path.join(ROOT, "report", "generated_fr")
os.makedirs(DST, exist_ok=True)
# longest phrases first so that sub-phrases do not pre-empt them
TR = [
    ("Family: cheapest setting (worst of", "Famille : réglage le moins cher (pire des"),
    ("Cheapest setting meeting it (worst seed)", "Réglage le moins cher qui la respecte (pire graine)"),
    ("Pricer (calm domain states)", "Pricer (états du domaine calme)"),
    ("Garman--Kohlhagen vanilla (for scale)", "Vanille Garman--Kohlhagen (pour l'échelle)"),
    ("Conditional quadrature", "Quadrature conditionnelle"),
    ("Tensor GH + conditioning", "GH tensorielle + conditionnement"),
    ("RQMC + conditioning", "RQMC + conditionnement"),
    ("Nested MC (vectorised)", "MC imbriqué (vectorisé)"),
    ("MC + geometric CV", "MC + VC géométrique"),
    ("MLP, batched, float", "MLP, par lots, float"),
    ("MLP, scalar, double", "MLP, scalaire, double"),
    ("training seed", "graine d'entraînement"),
    ("sd over outer seeds", "é.-t. sur graines ext."),
    ("Reference (quadrature", "Référence (quadrature"),
    ("Daily log-returns", "Log-rendements quotidiens"),
    ("Spot move to", "Choc spot jusqu'au"),
    ("Spots only", "Spots seuls"), ("Spread only", "Spread seul"),
    ("FX (spots+vols+corr.)", "Change (spots+vols+corr.)"),
    ("Hybrid calm", "Hybride calme"), ("Hybrid wide", "Hybride large"),
    ("MLP calm", "MLP calme"), ("MLP wide", "MLP large"),
    ("MLP (seed", "MLP (graine"),
    ("stressed vols/corr", "vols/corr. stressées"), ("Covid-like spots", "spots type Covid"),
    ("weeks left", "semaines restantes"),
    ("Ref.\\ peak PFE", "PFE max réf."), ("Ref.\\ CVA", "CVA réf."), ("Ref.\\ EEPE", "EEPE réf."),
    ("Ref.\\ time", "Temps réf."), ("MLP val.\\ RMSE", "RMSE val.\\ MLP"),
    ("peak PFE95", "PFE95 max"), ("peak PFE", "PFE max"),
    ("Best classical", "Meilleur classique"), ("break-even runs", "calculs pour rentabiliser"),
    ("max abs.\\ error", "erreur abs.\\ max"),
    ("Nested MC", "MC imbriqué"), ("Quadrature", "Quadrature"), ("Method", "Méthode"),
    ("Scenario", "Scénario"), ("Tolerance", "Tolérance"), ("Family", "Famille"), ("State", "État"),
    ("speed-up", "accélération"), ("training (s)", "entraînement (s)"), ("time (s)", "temps (s)"),
    (" time ", " temps "), ("& time", "& temps"), ("Joint", "Joint"), ("Calm", "Calme"), ("Base", "Base"),
    ("FX Feb--Apr", "Change fév.--avr."), ("never", "jamais"), ("Tol.", "Tol."),
    ("seeds)", "graines)"), ("f.b.", "repli"), ("MC + CV", "MC + VC"), ("MC+CV", "MC+VC"),
    ("RQMC + CV", "RQMC + VC"), ("$\\mu$s / price", "$\\mu$s / prix"),
    ("Quad.\\ ", "Quad.\\ "), ("% CI", "% IC"), ("Vol ", "Vol "), ("Corr.\\ ", "Corr.\\ "),
]
DEC = re.compile(r"(?<=\d)\.(?=\d)")
for f in glob.glob(os.path.join(SRC, "*.tex")):
    s = open(f, encoding="utf-8").read()
    if not f.endswith("macros.tex"):
        for a, b in TR:
            s = s.replace(a, b)
    s = DEC.sub("{,}", s)
    open(os.path.join(DST, os.path.basename(f)), "w", encoding="utf-8").write(s)
print("French tables written to", DST)
