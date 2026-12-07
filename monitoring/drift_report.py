"""Explanation drift report: PSI + KS on the SHAP distribution (and on raw features for comparison).

Reference = SHAP values of the training population (explainer loaded from MLflow).
Current   = one of the scenarios below, explained with the SAME explainer:
  * stable     : held-out test set (same population)            -> expected: no drift
  * drift      : riskier applicants (bigger/longer loans, negative balances, no savings)
  * irrelevant : shift on features the model barely uses        -> raw PSI high, SHAP PSI low
  * logs       : real traffic logged by the API in logs/predictions.jsonl

Outputs in reports/drift/: <scenario>.json, <scenario>.md, <scenario>_psi.png and an
Evidently HTML report on the SHAP columns. With --sweep: PSI vs drift intensity curve.

Usage:
    python -m monitoring.drift_report --scenario drift
    python -m monitoring.drift_report --all --sweep
    python -m monitoring.drift_report --scenario logs --fail-on-alert   # for a cron / CI job
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from monitoring.psi import ks, psi, status  # noqa: E402
from src import config  # noqa: E402
from src.data import FEATURES, encode, load_splits  # noqa: E402
from src.explain import shap_frame  # noqa: E402
from src.registry import load_bundle  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = config.REPORTS_DIR / "drift"


# ----------------------------------------------------------------------------- scenarios
def simulate_drift(df: pd.DataFrame, intensity: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Shift the applicant population towards riskier profiles (readable-label frame)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["credit_amount"] = d["credit_amount"] * (1 + 0.8 * intensity)
    d["duration"] = np.clip(d["duration"] + 12 * intensity, 1, 120)
    mask = rng.random(len(d)) < 0.5 * intensity
    d.loc[mask, "checking_status"] = "<0"
    mask = rng.random(len(d)) < 0.5 * intensity
    d.loc[mask, "savings_status"] = "<100"
    return d


def simulate_irrelevant_drift(df: pd.DataFrame, intensity: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Strong shift on weakly-used features only."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    mask = rng.random(len(d)) < 0.9 * intensity
    d.loc[mask, "num_dependents"] = 2
    d.loc[mask, "own_telephone"] = "yes"
    d.loc[mask, "existing_credits"] = 2
    return d


def load_logged_traffic() -> pd.DataFrame:
    if not config.PREDICTION_LOG.exists():
        raise FileNotFoundError(f"{config.PREDICTION_LOG} not found: call the API first "
                                "(python -m monitoring.simulate_traffic)")
    rows = [json.loads(line) for line in config.PREDICTION_LOG.read_text().splitlines() if line]
    return pd.DataFrame([r["features"] for r in rows])[FEATURES]


def current_matrix(scenario: str, test_readable: pd.DataFrame, intensity: float = 1.0) -> pd.DataFrame:
    if scenario == "stable":
        return encode(test_readable)
    if scenario == "drift":
        return encode(simulate_drift(test_readable, intensity))
    if scenario == "irrelevant":
        return encode(simulate_irrelevant_drift(test_readable, intensity))
    if scenario == "logs":
        return load_logged_traffic()
    raise ValueError(scenario)


# ----------------------------------------------------------------------------- metrics
def compare(ref_X, ref_shap, ref_proba, cur_X, cur_shap, cur_proba) -> dict:
    ref_imp = ref_shap.abs().mean()
    cur_imp = cur_shap.abs().mean()
    share = ref_imp / ref_imp.sum()          # share of the model's total attribution

    rows = []
    for f in FEATURES:
        s_psi = psi(ref_shap[f], cur_shap[f])
        s_ks, s_p = ks(ref_shap[f], cur_shap[f])
        important = bool(share[f] >= config.MIN_IMPORTANCE_SHARE)
        rows.append({
            "feature": f,
            "importance_share": round(float(share[f]), 4),
            "shap_psi": round(s_psi, 4), "shap_ks": round(s_ks, 4), "shap_ks_pvalue": round(s_p, 5),
            "feature_psi": round(psi(ref_X[f], cur_X[f]), 4),
            "mean_abs_shap_ref": round(float(ref_imp[f]), 4),
            "mean_abs_shap_cur": round(float(cur_imp[f]), 4),
            # PSI is scale-free: a feature with ~0 attribution can show a huge PSI on its SHAP
            # values without changing any decision. Only important features can raise an alert.
            "shap_status": status(s_psi, config.PSI_WARNING, config.PSI_ALERT) if important else "IGNORED",
        })
    per_feature = pd.DataFrame(rows).sort_values("shap_psi", ascending=False)

    rank_corr = float(spearmanr(ref_imp[FEATURES], cur_imp[FEATURES]).statistic)
    ref_top3 = list(ref_imp.sort_values(ascending=False).index[:3])
    cur_top3 = list(cur_imp.sort_values(ascending=False).index[:3])

    pred_psi = psi(ref_proba, cur_proba)
    max_shap_psi = float(per_feature["shap_psi"].max())
    important_rows = per_feature[per_feature["shap_status"] != "IGNORED"]
    max_important_psi = float(important_rows["shap_psi"].max())
    weighted_psi = float((per_feature["shap_psi"] * per_feature["importance_share"]).sum())
    n_alert = int((per_feature["shap_status"] == "ALERT").sum())
    overall = "ALERT" if (max_important_psi >= config.PSI_ALERT or rank_corr < 0.8) else \
        "WARNING" if max_important_psi >= config.PSI_WARNING else "OK"

    return {
        "summary": {
            "n_reference": int(len(ref_X)), "n_current": int(len(cur_X)),
            "overall_status": overall,
            "max_shap_psi_important": round(max_important_psi, 4),
            "importance_weighted_shap_psi": round(weighted_psi, 4),
            "max_shap_psi": round(max_shap_psi, 4),
            "n_features_shap_alert": n_alert,
            "max_feature_psi": round(float(per_feature["feature_psi"].max()), 4),
            "prediction_psi": round(pred_psi, 4),
            "mean_proba_reference": round(float(np.mean(ref_proba)), 4),
            "mean_proba_current": round(float(np.mean(cur_proba)), 4),
            "shap_importance_rank_spearman": round(rank_corr, 4),
            "top3_reference": ref_top3, "top3_current": cur_top3,
        },
        "per_feature": per_feature.to_dict(orient="records"),
    }


# ----------------------------------------------------------------------------- outputs
def _plot(per_feature: pd.DataFrame, scenario: str):
    pf = per_feature.sort_values("shap_psi")
    y = np.arange(len(pf))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(y - 0.2, pf["shap_psi"], 0.4, label="PSI des valeurs SHAP")
    ax.barh(y + 0.2, pf["feature_psi"], 0.4, label="PSI des variables brutes", alpha=0.6)
    ax.axvline(config.PSI_WARNING, ls="--", c="orange", lw=1)
    ax.axvline(config.PSI_ALERT, ls="--", c="red", lw=1)
    ax.set_yticks(y, pf["feature"])
    ax.set_xlabel("PSI")
    ax.set_title(f"Dérive des explications – scénario « {scenario} »")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = OUT_DIR / f"{scenario}_psi.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _markdown(result: dict, scenario: str) -> str:
    s = result["summary"]
    lines = [
        f"# Rapport de dérive des explications – `{scenario}`", "",
        f"**Statut global : {s['overall_status']}**", "",
        "| Indicateur | Valeur |", "|---|---|",
        f"| Échantillons (réf. / courant) | {s['n_reference']} / {s['n_current']} |",
        f"| PSI SHAP max (variables importantes, part ≥ {config.MIN_IMPORTANCE_SHARE:.0%}) | "
        f"{s['max_shap_psi_important']} |",
        f"| PSI SHAP pondéré par l'importance | {s['importance_weighted_shap_psi']} |",
        f"| PSI SHAP max (toutes variables) | {s['max_shap_psi']} |",
        f"| Variables en alerte SHAP (PSI ≥ {config.PSI_ALERT}) | {s['n_features_shap_alert']} |",
        f"| PSI variables brutes max | {s['max_feature_psi']} |",
        f"| PSI des probabilités prédites | {s['prediction_psi']} |",
        f"| Proba. moyenne de défaut (réf. → courant) | {s['mean_proba_reference']} → "
        f"{s['mean_proba_current']} |",
        f"| Spearman du classement d'importance SHAP | {s['shap_importance_rank_spearman']} |",
        f"| Top-3 SHAP (réf.) | {', '.join(s['top3_reference'])} |",
        f"| Top-3 SHAP (courant) | {', '.join(s['top3_current'])} |", "",
        "| Variable | Part d'importance | PSI SHAP | KS SHAP | p-value KS | PSI brute | "
        "mean\\|SHAP\\| réf → courant | Statut |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["per_feature"]:
        lines.append(f"| {r['feature']} | {r['importance_share']:.1%} | {r['shap_psi']} | {r['shap_ks']} | "
                     f"{r['shap_ks_pvalue']} | {r['feature_psi']} | {r['mean_abs_shap_ref']} → "
                     f"{r['mean_abs_shap_cur']} | {r['shap_status']} |")
    return "\n".join(lines) + "\n"


def _evidently(ref_shap: pd.DataFrame, cur_shap: pd.DataFrame, scenario: str):
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except Exception as exc:  # evidently is optional at runtime
        print(f"[evidently] skipped: {exc}")
        return None
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_shap.add_prefix("shap__"), current_data=cur_shap.add_prefix("shap__"))
    path = OUT_DIR / f"{scenario}_evidently_shap.html"
    report.save_html(str(path))
    return path


# ----------------------------------------------------------------------------- main
class Context:
    def __init__(self):
        self.bundle = load_bundle()
        X_train, _, _, _, _, self.test_readable = load_splits()
        self.ref_X = X_train.reset_index(drop=True)
        self.ref_shap = shap_frame(self.bundle.explainer, self.ref_X)
        self.ref_proba = self.bundle.model.predict_proba(self.ref_X)[:, 1]

    def evaluate(self, scenario: str, intensity: float = 1.0) -> tuple[dict, pd.DataFrame]:
        cur_X = current_matrix(scenario, self.test_readable, intensity).reset_index(drop=True)
        cur_shap = shap_frame(self.bundle.explainer, cur_X)
        cur_proba = self.bundle.model.predict_proba(cur_X)[:, 1]
        return compare(self.ref_X, self.ref_shap, self.ref_proba, cur_X, cur_shap, cur_proba), cur_shap


def run_scenario(ctx: Context, scenario: str, with_evidently: bool = True) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result, cur_shap = ctx.evaluate(scenario)
    result["scenario"] = scenario
    result["model_version"] = ctx.bundle.metadata.get("model_version")
    (OUT_DIR / f"{scenario}.json").write_text(json.dumps(result, indent=2))
    (OUT_DIR / f"{scenario}.md").write_text(_markdown(result, scenario), encoding="utf-8")
    _plot(pd.DataFrame(result["per_feature"]), scenario)
    if with_evidently:
        _evidently(ctx.ref_shap, cur_shap, scenario)
    s = result["summary"]
    print(f"[{scenario:10s}] status={s['overall_status']:7s} "
          f"shap_psi_important={s['max_shap_psi_important']:.3f} "
          f"weighted={s['importance_weighted_shap_psi']:.3f} max_shap_psi={s['max_shap_psi']:.3f} "
          f"max_feature_psi={s['max_feature_psi']:.3f} pred_psi={s['prediction_psi']:.3f} "
          f"rank_spearman={s['shap_importance_rank_spearman']:.3f} top3={s['top3_current']}")
    return result


def run_sweep(ctx: Context) -> pd.DataFrame:
    rows = []
    for k in np.linspace(0, 1, 11):
        res, _ = ctx.evaluate("drift", float(k))
        s = res["summary"]
        rows.append({"intensity": round(float(k), 2), "status": s["overall_status"],
                     "shap_psi_important": s["max_shap_psi_important"],
                     "weighted_shap_psi": s["importance_weighted_shap_psi"],
                     "max_shap_psi": s["max_shap_psi"],
                     "max_feature_psi": s["max_feature_psi"], "prediction_psi": s["prediction_psi"],
                     "mean_proba": s["mean_proba_current"],
                     "rank_spearman": s["shap_importance_rank_spearman"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["intensity"], df["shap_psi_important"], "o-", label="PSI SHAP max (var. importantes)")
    ax.plot(df["intensity"], df["weighted_shap_psi"], "^-", label="PSI SHAP pondéré")
    ax.plot(df["intensity"], df["prediction_psi"], "s-", label="PSI des prédictions")
    ax.axhline(config.PSI_WARNING, ls="--", c="orange", lw=1, label="seuil warning (0.1)")
    ax.axhline(config.PSI_ALERT, ls="--", c="red", lw=1, label="seuil alerte (0.25)")
    ax.set_xlabel("intensité de la dérive simulée")
    ax.set_ylabel("PSI")
    ax.set_title("Sensibilité du monitoring à l'intensité de la dérive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sweep.png", dpi=130)
    plt.close(fig)
    print(df.to_string(index=False))
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="drift", choices=["stable", "drift", "irrelevant", "logs"])
    p.add_argument("--all", action="store_true", help="run stable, drift and irrelevant")
    p.add_argument("--sweep", action="store_true", help="PSI vs drift intensity curve")
    p.add_argument("--no-evidently", action="store_true")
    p.add_argument("--fail-on-alert", action="store_true", help="exit code 1 if status is ALERT")
    args = p.parse_args(argv)

    ctx = Context()
    scenarios = ["stable", "drift", "irrelevant"] if args.all else [args.scenario]
    results = [run_scenario(ctx, s, not args.no_evidently) for s in scenarios]
    if args.sweep:
        run_sweep(ctx)
    if args.fail_on_alert and any(r["summary"]["overall_status"] == "ALERT" for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
