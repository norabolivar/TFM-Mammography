"""
Subgroup variables of the two datasets, one row per image (shared by subgroup_analysis.py and paired_analysis.py).

  group_variables(cbis_manifest, cbis_abnormalities, tompei_manifest) -> {"cbis": DataFrame, "tompei": DataFrame}, indexed by image id
    CBIS-DDSM : density (1 fatty ... 4 extremely dense), lesion_type (mass, calcification, mass+calcification), subtlety (lowest rating of the
                abnormalities of the image: 1-2 subtle, 3, 4-5 obvious)
    CMMD1     : age_band (<40, 40-49, >=50), finding_type (from the polygon labels of the MLO view of the breast), density
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

DENS = {1: "1 fatty", 2: "2 scattered", 3: "3 heterogeneous", 4: "4 extremely dense"}

def group_variables(cbis_manifest, cbis_abnormalities, tompei_manifest):
    if not Path(cbis_abnormalities).exists(): sys.exit("abnormalities.csv not found: %s (written by audit_cbis_full.py; pass --cbis-abnormalities)" % cbis_abnormalities)
    cb = pd.read_csv(cbis_manifest, usecols=["img", "density"]).rename(columns={"img": "id"})
    ab = pd.read_csv(cbis_abnormalities)
    miss = [c for c in ("img", "kind", "subtlety") if c not in ab.columns]
    if miss: sys.exit("abnormalities.csv lacks columns %s; found %s" % (miss, list(ab.columns)[:20]))
    t = ab.groupby("img").agg(kinds=("kind", lambda s: "+".join(sorted(set(s)))), subtlety=("subtlety", "min")).reset_index().rename(columns={"img": "id"})
    cb = cb.merge(t, on="id", how="left")
    cb["density_g"] = cb.density.map(lambda x: DENS.get(int(x)) if pd.notna(x) else np.nan)
    cb["lesion_type"] = cb.kinds.map({"mass": "mass", "calc": "calcification", "calc+mass": "mass+calcification"})
    cb["subtlety_g"] = pd.cut(cb.subtlety, [0, 2, 3, 5], labels=["1-2 subtle", "3", "4-5 obvious"]).astype(object)
    CB = cb.set_index("id")[["density_g", "lesion_type", "subtlety_g"]].rename(columns={"density_g": "density", "subtlety_g": "subtlety"})

    tm = pd.read_csv(tompei_manifest, usecols=["image_id", "breast", "age_f", "density_cat", "lesion_types"]).rename(columns={"image_id": "id"})
    bt = tm.dropna(subset=["lesion_types"]).groupby("breast").lesion_types.first()          # the polygons exist on the MLO view only: the finding type belongs to the breast
    def finding(types):
        if pd.isna(types): return np.nan
        tok = {x.strip().lower() for x in str(types).split("+")}; M, C, O = {"mass", "fa", "lipoma"}, {"calc"}, {"dist", "fad"}
        if tok & O: return "distortion / asymmetry / other"
        if tok & M and tok & C: return "mass+calcification"
        return "mass" if tok & M else ("calcification" if tok & C else "distortion / asymmetry / other")
    tm["finding_type"] = tm.breast.map(bt).map(finding)
    tm["age_band"] = np.select([tm.age_f < 40, tm.age_f < 50, tm.age_f >= 50], ["<40", "40-49", ">=50"], default="")
    tm["age_band"] = tm.age_band.replace("", np.nan)
    tm["density"] = tm.density_cat.map(lambda x: DENS.get(int(x)) if pd.notna(x) else np.nan)
    TM = tm.set_index("id")[["age_band", "finding_type", "density"]]
    return {"cbis": CB, "tompei": TM}