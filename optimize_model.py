"""Systematic model optimisation on historical international data.

Goal: extract maximum predictive accuracy from the EXISTING data — no new
features. Runs a leakage-free, walk-forward evaluation (each team's form is
as-of the match; Elo is trained only on prior matches) over the most recent
internationals, then:

  1. reports current performance (default params, equal weights),
  2. runs a component ablation (standalone + leave-one-out) to see which
     models add value and whether any hurt,
  3. coordinate-optimises the key parameters against LOG-LOSS,
  4. optimises ensemble weights, applies calibration (train/test split),
  5. prints current vs optimised metrics and the parameter changes.

It tunes the real production functions (now parameterised), so the winning
values can be pasted straight back into the module defaults.

Run:  py optimize_model.py
"""

from __future__ import annotations

import math
from collections import deque

from worldcup_predictor.data.csv_provider import CSVHistoricalProvider
from worldcup_predictor.data.provider import Team, MatchResult
from worldcup_predictor.model.strength import estimate_strength
from worldcup_predictor.model.poisson import predict_scoreline
from worldcup_predictor.model.elo import EloModel
from worldcup_predictor.model import form as form_model
from worldcup_predictor.analysis.calibration import TemperatureCalibrator, calibration_report

FORM_WINDOW = 12
EVAL_N = 5000          # most-recent matches used for evaluation
RESULTS = "datasets/results.csv"

DEFAULTS = dict(rho=-0.05, elo_k=32.0, home_elo=65.0, decay=0.85, shrink_k=8.0,
                form_blend=0.30, form_decay=0.80, form_scale=2.2, form_sep=130.0,
                draw_base=0.28, draw_scale=250.0,
                weights=(1/3, 1/3, 1/3))


# --------------------------------------------------------------------------
def build_samples():
    prov = CSVHistoricalProvider(RESULTS)
    hist = prov.historical_matches()
    baseline = prov.population_baseline()
    recent = {}
    samples = []
    start = max(0, len(hist) - EVAL_N)
    for i, m in enumerate(hist):
        if i >= start:
            ra, rb = recent.get(m.home), recent.get(m.away)
            if ra and rb and len(ra) >= 4 and len(rb) >= 4:
                actual = 0 if m.goals_home > m.goals_away else (1 if m.goals_home == m.goals_away else 2)
                samples.append({"gi": i, "home": m.home, "away": m.away,
                                "neutral": m.neutral, "actual": actual,
                                "ra": list(ra), "rb": list(rb)})
        recent.setdefault(m.home, deque(maxlen=FORM_WINDOW)).append(
            MatchResult(m.date, m.away, m.goals_home, m.goals_away,
                        "neutral" if m.neutral else "home", m.competition))
        recent.setdefault(m.away, deque(maxlen=FORM_WINDOW)).append(
            MatchResult(m.date, m.home, m.goals_away, m.goals_home,
                        "neutral" if m.neutral else "away", m.competition))
    return prov, hist, baseline, samples


def elo_probs(hist, samples, k, home_elo):
    gi = {s["gi"]: idx for idx, s in enumerate(samples)}
    out = [None] * len(samples)
    elo = EloModel(k, home_elo)
    for i, m in enumerate(hist):
        if i in gi:
            adv = 0.0 if m.neutral else home_elo
            out[gi[i]] = elo.probs_from_ratings(elo.rating(m.home) + adv, elo.rating(m.away))
        elo.update(m.home, m.away, m.goals_home, m.goals_away,
                   neutral=m.neutral, importance=getattr(m, "importance", 1.0))
    return out


def dc_probs(samples, baseline, rho, decay, shrink_k, form_blend):
    out = []
    for s in samples:
        ta = Team(s["home"], "", recent_matches=s["ra"])
        tb = Team(s["away"], "", recent_matches=s["rb"])
        sa = estimate_strength(ta, baseline, decay=decay, shrink_k=shrink_k, form_blend=form_blend)
        sb = estimate_strength(tb, baseline, decay=decay, shrink_k=shrink_k, form_blend=form_blend)
        la = max(0.15, min(5.0, baseline * sa.attack * sb.defence))
        lb = max(0.15, min(5.0, baseline * sb.attack * sa.defence))
        sc = predict_scoreline(la, lb, rho=rho)
        out.append((sc.prob_home_win, sc.prob_draw, sc.prob_away_win))
    return out


def form_probs(samples, fdecay, scale, sep, draw_base, draw_scale):
    out = []
    for s in samples:
        ta = Team(s["home"], "", recent_matches=s["ra"])
        tb = Team(s["away"], "", recent_matches=s["rb"])
        out.append(form_model.outcome_probs(ta, tb, decay=fdecay, logistic_scale=scale,
                                            separation_points=sep, draw_base=draw_base,
                                            draw_scale=draw_scale))
    return out


def logloss(probs, samples):
    t = 0.0
    for p, s in zip(probs, samples):
        t += -math.log(max(1e-12, p[s["actual"]]))
    return t / len(samples)


def brier(probs, samples):
    t = 0.0
    for p, s in zip(probs, samples):
        t += sum((p[k] - (1.0 if k == s["actual"] else 0.0)) ** 2 for k in range(3))
    return t / len(samples)


def blend(lists, w):
    out = []
    tot = sum(w)
    for tup in zip(*lists):
        h = sum(w[j] * tup[j][0] for j in range(len(w))) / tot
        d = sum(w[j] * tup[j][1] for j in range(len(w))) / tot
        a = sum(w[j] * tup[j][2] for j in range(len(w))) / tot
        s = h + d + a
        out.append((h / s, d / s, a / s))
    return out


# --------------------------------------------------------------------------
def main():
    prov, hist, baseline, samples = build_samples()
    print(f"Evaluation set: {len(samples)} matches (as-of, leakage-free), "
          f"baseline {baseline:.3f}")

    P = dict(DEFAULTS)

    # ---- CURRENT (defaults, equal weights) ------------------------------
    dc0 = dc_probs(samples, baseline, P["rho"], P["decay"], P["shrink_k"], P["form_blend"])
    el0 = elo_probs(hist, samples, P["elo_k"], P["home_elo"])
    fm0 = form_probs(samples, P["form_decay"], P["form_scale"], P["form_sep"],
                     P["draw_base"], P["draw_scale"])
    ens0 = blend([dc0, el0, fm0], P["weights"])
    print("\n=== CURRENT (defaults, equal weights) ===")
    for name, pr in [("dixon_coles", dc0), ("elo", el0), ("form", fm0), ("ensemble", ens0)]:
        print(f"  {name:<12} log-loss {logloss(pr, samples):.4f}  brier {brier(pr, samples):.4f}")
    base_ll = logloss(ens0, samples)

    # ---- ablation: leave-one-out ----------------------------------------
    print("\n=== ABLATION (equal-weight subsets) ===")
    comp = {"dixon_coles": dc0, "elo": el0, "form": fm0}
    for subset in [("dixon_coles", "elo", "form"), ("dixon_coles", "elo"),
                   ("dixon_coles", "form"), ("elo", "form"),
                   ("dixon_coles",), ("elo",), ("form",)]:
        pr = blend([comp[c] for c in subset], tuple([1] * len(subset)))
        print(f"  {'+'.join(subset):<26} log-loss {logloss(pr, samples):.4f}")

    # ---- coordinate optimisation (vs log-loss) --------------------------
    print("\n=== OPTIMISING (coordinate descent on log-loss) ===")

    # Elo k + home_elo (Elo standalone)
    best = (P["elo_k"], P["home_elo"], logloss(el0, samples))
    for k in (20, 28, 36, 44, 56):
        for he in (40, 65, 90, 110):
            ll = logloss(elo_probs(hist, samples, k, he), samples)
            if ll < best[2]:
                best = (k, he, ll)
    P["elo_k"], P["home_elo"] = best[0], best[1]
    el = elo_probs(hist, samples, P["elo_k"], P["home_elo"])
    print(f"  Elo:   k={P['elo_k']} home_elo={P['home_elo']}  (log-loss {best[2]:.4f})")

    # rho (DC standalone), then decay/shrink/form_blend
    def dc_ll(rho, decay, shrink, fb):
        return logloss(dc_probs(samples, baseline, rho, decay, shrink, fb), samples)
    best = (P["rho"], dc_ll(P["rho"], P["decay"], P["shrink_k"], P["form_blend"]))
    for rho in (-0.15, -0.10, -0.05, 0.0, 0.05):
        ll = dc_ll(rho, P["decay"], P["shrink_k"], P["form_blend"])
        if ll < best[1]:
            best = (rho, ll)
    P["rho"] = best[0]
    for decay in (0.75, 0.80, 0.85, 0.90, 0.95):
        ll = dc_ll(P["rho"], decay, P["shrink_k"], P["form_blend"])
        if ll < best[1]:
            best = (decay, ll); P["decay"] = decay
    best = (P["decay"], dc_ll(P["rho"], P["decay"], P["shrink_k"], P["form_blend"]))
    for sk in (4, 8, 12, 20, 30):
        ll = dc_ll(P["rho"], P["decay"], sk, P["form_blend"])
        if ll < best[1]:
            best = (sk, ll); P["shrink_k"] = sk
    best = (P["form_blend"], dc_ll(P["rho"], P["decay"], P["shrink_k"], P["form_blend"]))
    for fb in (0.0, 0.15, 0.30, 0.45, 0.60):
        ll = dc_ll(P["rho"], P["decay"], P["shrink_k"], fb)
        if ll < best[1]:
            best = (fb, ll); P["form_blend"] = fb
    dc = dc_probs(samples, baseline, P["rho"], P["decay"], P["shrink_k"], P["form_blend"])
    print(f"  DC:    rho={P['rho']} decay={P['decay']} shrink_k={P['shrink_k']} "
          f"form_blend={P['form_blend']}  (log-loss {logloss(dc, samples):.4f})")

    # form params (form standalone)
    def fm_ll(fd, sc, sp):
        return logloss(form_probs(samples, fd, sc, sp, P["draw_base"], P["draw_scale"]), samples)
    best = (fm_ll(P["form_decay"], P["form_scale"], P["form_sep"]),)
    for fd in (0.70, 0.80, 0.90):
        for sc in (1.6, 2.2, 2.8):
            for sp in (90, 130, 170):
                ll = fm_ll(fd, sc, sp)
                if ll < best[0]:
                    best = (ll,); P["form_decay"], P["form_scale"], P["form_sep"] = fd, sc, sp
    fm = form_probs(samples, P["form_decay"], P["form_scale"], P["form_sep"],
                    P["draw_base"], P["draw_scale"])
    print(f"  Form:  decay={P['form_decay']} scale={P['form_scale']} sep={P['form_sep']}"
          f"  (log-loss {logloss(fm, samples):.4f})")

    # draw shaping (re-derive elo+form on the ensemble)
    best = (base_ll,)
    for db in (0.22, 0.26, 0.30, 0.34):
        for ds in (180, 230, 280, 340):
            el_d = elo_with_draw(hist, samples, P["elo_k"], P["home_elo"], db, ds)
            fm_d = form_probs(samples, P["form_decay"], P["form_scale"], P["form_sep"], db, ds)
            ll = logloss(blend([dc, el_d, fm_d], P["weights"]), samples)
            if ll < best[0]:
                best = (ll,); P["draw_base"], P["draw_scale"] = db, ds
    el = elo_with_draw(hist, samples, P["elo_k"], P["home_elo"], P["draw_base"], P["draw_scale"])
    fm = form_probs(samples, P["form_decay"], P["form_scale"], P["form_sep"], P["draw_base"], P["draw_scale"])
    print(f"  Draw:  base={P['draw_base']} scale={P['draw_scale']}")

    # ensemble weights (grid simplex), regularised toward equal
    best_w, best_ll = P["weights"], logloss(blend([dc, el, fm], P["weights"]), samples)
    n = 20
    for i in range(n + 1):
        for j in range(n + 1 - i):
            w = (i / n, j / n, (n - i - j) / n)
            ll = logloss(blend([dc, el, fm], w), samples)
            if ll < best_ll:
                best_ll, best_w = ll, w
    # shrink toward equal (large sample => trust more; here ~5000 => strong)
    shrink = len(samples) / (len(samples) + 400)
    eq = 1 / 3
    P["weights"] = tuple(shrink * best_w[k] + (1 - shrink) * eq for k in range(3))
    P["weights"] = tuple(x / sum(P["weights"]) for x in P["weights"])
    ens = blend([dc, el, fm], P["weights"])
    print(f"  Weights (regularised): dc={P['weights'][0]:.2f} elo={P['weights'][1]:.2f} "
          f"form={P['weights'][2]:.2f}  (raw optimum {tuple(round(x,2) for x in best_w)})")

    # ---- calibration on held-out split ----------------------------------
    cut = int(len(samples) * 0.6)
    train = [{"probs": ens[i], "actual": ["home", "draw", "away"][samples[i]["actual"]]}
             for i in range(cut)]
    test = [{"probs": ens[i], "actual": ["home", "draw", "away"][samples[i]["actual"]]}
            for i in range(cut, len(samples))]
    cal = TemperatureCalibrator.fit(train)
    raw_test = calibration_report(test)
    cal_test = calibration_report([{"probs": cal.transform(r["probs"]), "actual": r["actual"]}
                                   for r in test])
    print(f"  Calibration: temperature {cal.temperature:.2f} (held-out test)")

    # ---- summary --------------------------------------------------------
    print("\n=== CURRENT vs OPTIMISED (full eval set) ===")
    print(f"  {'':<20}{'log-loss':>10}{'brier':>9}")
    print(f"  {'current ensemble':<20}{logloss(ens0, samples):>10.4f}{brier(ens0, samples):>9.4f}")
    print(f"  {'optimised ensemble':<20}{logloss(ens, samples):>10.4f}{brier(ens, samples):>9.4f}")
    print(f"\n  Held-out calibration (test split):")
    print(f"    raw        ECE {raw_test['ece']:.3f}  logloss {raw_test['mean_log_loss']:.4f}")
    print(f"    calibrated ECE {cal_test['ece']:.3f}  logloss {cal_test['mean_log_loss']:.4f}")

    print("\n=== PARAMETER CHANGES ===")
    for key in ("rho", "elo_k", "home_elo", "decay", "shrink_k", "form_blend",
                "form_decay", "form_scale", "form_sep", "draw_base", "draw_scale"):
        if DEFAULTS[key] != P[key]:
            print(f"  {key:<12} {DEFAULTS[key]}  ->  {P[key]}")
    print(f"  weights      (1/3,1/3,1/3)  ->  "
          f"({P['weights'][0]:.2f},{P['weights'][1]:.2f},{P['weights'][2]:.2f})")
    print(f"  calibration  T=1.00  ->  T={cal.temperature:.2f}")


def elo_with_draw(hist, samples, k, home_elo, draw_base, draw_scale):
    """Elo probs with a specific draw shaping (re-walk, apply draw params)."""
    from worldcup_predictor.model.probs import expected_to_wdl
    gi = {s["gi"]: idx for idx, s in enumerate(samples)}
    out = [None] * len(samples)
    elo = EloModel(k, home_elo)
    for i, m in enumerate(hist):
        if i in gi:
            adv = 0.0 if m.neutral else home_elo
            ra, rb = elo.rating(m.home) + adv, elo.rating(m.away)
            exp = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            out[gi[i]] = expected_to_wdl(exp, ra - rb, draw_base=draw_base, draw_scale=draw_scale)
        elo.update(m.home, m.away, m.goals_home, m.goals_away,
                   neutral=m.neutral, importance=getattr(m, "importance", 1.0))
    return out


if __name__ == "__main__":
    main()
