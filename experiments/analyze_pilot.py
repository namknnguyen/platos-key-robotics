"""Recipe progression on the development seed (exploratory). Reads runs/_pilot/*.csv only."""
import os, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "runs", "_pilot"); OUT = os.path.join(ROOT, "analysis", "pilot"); os.makedirs(OUT, exist_ok=True)
steps = [("1 plain (32-d latent, play whitening)", "swap_z32_iso1.0_st3000.csv"),
         ("2 + split world/body latent", "swap_z32_iso1.0_st3000_split1_zw8.csv"),
         ("2b split, no isotropy term", "swap_z32_iso0.0_st3000_split1_zw8.csv"),
         ("3 + sensor-group-balanced loss", "swap_z32_iso1.0_st3000_split1_zw8_bal1.csv"),
         ("3b same, 6-d world latent", "swap_z32_iso1.0_st3000_split1_zw6_bal1.csv"),
         ("4 + calibration whitening (v1 recipe)", "swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1.csv"),
         ("5 + per-stream encoders (v2 recipe)", "swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1_streams2.csv")]
HEAT = {"C4", "E3"}; rows = []
for name, f in steps:
    d = pd.read_csv(os.path.join(P, f)); r = d[d.kind == "procrustes"].copy()
    heat = r.donor.isin(HEAT) | r.recip.isin(HEAT)
    rows.append(dict(recipe=name, file=f, n_pairs=len(r), rot_r2_median=r.r2.median(), rot_r2_median_metric_pairs=r[~heat].r2.median(),
                     rot_r2_median_heat_pairs=r[heat].r2.median(), rot_err_ee_median=r.err_ee.median(),
                     ridge_r2_median=d[d.kind == "ridge"].r2.median(), random_rot_r2_median=d[d.kind == "random_rot"].r2.median(),
                     self_r2_median=d[d.kind == "self"].r2.median()))
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "recipe_progression.csv"), index=False)
print(t.drop(columns="file").round(3).to_string(index=False))
