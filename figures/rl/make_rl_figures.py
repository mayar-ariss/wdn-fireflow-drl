"""Figures for the multi-discrete PPO fire-response track.

Three figures, each answering one question:

  training_curves.png      do the five strategies improve, and against what reference?
  strategy_comparison.png  which architecture wins, and does any beat the design alone?
  fire_vs_band.png         what does each trade — fire delivered vs the service floor?

THE REFERENCE IS ``do_nothing``, and only that. It is the zoned pump+PRV design
operating unaided, so it answers the question that matters: does a learned policy add
anything over the design by itself? ``max_pumps_valves`` is deliberately NOT plotted —
once the 55 m band ceiling is priced in the reward it is a degenerate policy (open every
actuator at step 0, never act again). It is useful for detecting a broken objective and
misleading as a performance reference.

COLOUR follows the job. The five strategies are an IDENTITY, so they take categorical
slots 1-5 in fixed order, never cycled. ``do_nothing`` is not a sixth series — it is a
reference LEVEL, drawn as a neutral rule and directly labelled, which also keeps the
strategies' hue assignment stable when one is missing. Three of the five slots sit below
3:1 on the light surface (validated: worst adjacent CVD dE 9.1), so the relief rule
applies throughout — every bar carries a direct value label and every line is labelled at
its end. Text wears ink tokens; a coloured mark beside a label carries identity.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NET = "morganfield"                  # the ablation network

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dededa"
REF = "#6f6e69"                      # neutral: the reference is not a series
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

# Parameter counts as built by rl.model_factory.build_actor_critic_md. Config 5
# resolves to the same sum-aggregation GNN as config 4; its n_heads key does nothing.
STRATEGIES = [
    ("1_mlp_ppo_small_md", "MLP small\n286k"),
    ("2_mlp_ppo_matched_md", "MLP matched\n117k"),
    ("3_gnn_ppo_no_skip_md", "GNN no-skip\n45k"),
    ("4_gnn_ppo_full_md", "GNN full\n87k"),
    ("5_gnn_ppo_hea_md", "GNN full, cfg 5\n87k"),
]
COLOR = {k: SLOTS[i] for i, (k, _) in enumerate(STRATEGIES)}
LABEL = dict(STRATEGIES)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "font.family": "serif",
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 0.9,
})


def _despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)          # grid behind marks, never cutting through them


RUN_NAME = {
    "1_mlp_ppo_small_md": "mlp_small",
    "2_mlp_ppo_matched_md": "mlp_matched",
    "3_gnn_ppo_no_skip_md": "gnn_no_skip",
    "4_gnn_ppo_full_md": "gnn_full",
    "5_gnn_ppo_hea_md": "gnn_hea",
}


def run_dir(net: str, cfg_key: str) -> Path:
    """NEWEST run directory for this config.

    The trainer never overwrites: a repeated run becomes ``<name>_1``, ``_2``, ... So
    matching on the name alone can return a stale directory, such as a smoke test
    sitting next to the real runs. Pick by modification time,
    and require the name to match exactly up to the numeric suffix so ``mlp_small``
    cannot swallow ``mlp_matched``.
    """
    base = RUN_NAME.get(cfg_key)
    if base is None:
        return ROOT / "runs" / net / "__missing__"
    want = f"{net}_{base}"
    cands = [d for d in (ROOT / "runs" / net).glob(f"{want}*")
             if d.is_dir() and (d.name == want or d.name[len(want):].lstrip("_").isdigit())]
    if not cands:
        return ROOT / "runs" / net / "__missing__"
    # newest by the metrics file when present, else by directory mtime
    def _stamp(d: Path) -> float:
        m = d / "logs" / "metrics.jsonl"
        return m.stat().st_mtime if m.exists() else d.stat().st_mtime
    return max(cands, key=_stamp)


def load_curve(net: str, cfg_key: str):
    p = run_dir(net, cfg_key) / "logs" / "metrics.jsonl"
    if not p.exists():
        return None, None
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    # episode_return_mean is the UNDISCOUNTED episode return -- the same
    # quantity the eval JSONs and the do-nothing bar report. `return_mean`
    # is the gamma-discounted rollout return (~40 % smaller at len~100,
    # gamma 0.99) and must not be plotted against the undiscounted bar.
    key = "episode_return_mean" if any("episode_return_mean" in r for r in rows) else "return_mean"
    xs = [r["env_step"] for r in rows if key in r and "env_step" in r]
    ys = [r[key] for r in rows if key in r and "env_step" in r]
    if not xs:
        return None, None
    return np.asarray(xs, float), np.asarray(ys, float)


def do_nothing(net: str, metric: str = "return_mean"):
    p = ROOT / "runs" / net / "baselines_md" / "baseline_results_md_full.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8")).get("policies", {}).get("do_nothing", {})
    # Prefer the ALL-episode return when present: under the
    # absorbing-state reward, convergence-failure episodes carry honest (very
    # negative) returns and the trainer's curves include them, so the reference
    # line must too. return_mean alone excludes them.
    if metric == "return_mean" and d.get("return_mean_all") is not None:
        return d["return_mean_all"]
    return d.get(metric)


# =============================================================== figure 1
def fig_training_curves():
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    _despine(ax)
    ref = do_nothing(NET)
    plotted = 0
    for key, _ in STRATEGIES:
        xs, ys = load_curve(NET, key)
        if xs is None:
            continue
        plotted += 1
        ax.plot(xs / 1000.0, ys, color=COLOR[key], lw=2.0, solid_capstyle="round")
        ax.annotate(LABEL[key].replace("\n", " "), xy=(xs[-1] / 1000.0, ys[-1]),
                    xytext=(5, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=7, color=COLOR[key])
    if ref is not None:
        ax.axhline(ref, color=REF, lw=1.5, ls=(0, (5, 3)))
        ax.annotate(f"design alone (do nothing)  {ref:,.0f}",
                    xy=(0.012, ref), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points",
                    fontsize=7, color=REF, ha="left", va="bottom")
    if not plotted:
        ax.text(0.5, 0.5, "no training runs yet", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=INK_2)
    ax.set_xlabel("environment steps [thousands]")
    ax.set_ylabel("mean episode return")
    ax.set_title(f"Five training strategies on {NET} — higher is better",
                 fontsize=10.5, loc="left", color=INK)
    fig.text(0.008, 0.006,
             "each curve is labelled at its end; the dashed rule is the zoned design "
             "operating unaided — the reference a learned policy has to beat",
             fontsize=6.5, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    p = OUT / "training_curves.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    return p, plotted


# =============================================================== figure 2
def fig_strategy_comparison():
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    _despine(ax)
    vals, cols, labs = [], [], []
    for key, lab in STRATEGIES:
        _xs, ys = load_curve(NET, key)
        vals.append(float(ys[-1]) if ys is not None and len(ys) else np.nan)
        cols.append(COLOR[key]); labs.append(lab)
    xs_ = np.arange(len(vals), dtype=float)
    ax.bar(xs_, vals, width=0.55, color=cols, linewidth=0)
    ref = do_nothing(NET)
    finite = [v for v in vals if not np.isnan(v)]
    lo = min(finite + ([ref] if ref is not None else []) + [0.0])
    span = abs(lo) or 1.0
    for x, v in zip(xs_, vals):
        if np.isnan(v):
            ax.annotate("not trained", xy=(x, 0), xytext=(0, -10),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=6.5, color=INK_2, rotation=90)
            continue
        ax.annotate(f"{v:,.0f}", xy=(x, v), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=8, color=INK)
    if ref is not None:
        ax.axhline(ref, color=REF, lw=1.5, ls=(0, (5, 3)))
        ax.annotate(f"design alone  {ref:,.0f}", xy=(len(vals) - 0.45, ref),
                    xytext=(0, 4), textcoords="offset points", fontsize=7,
                    color=REF, ha="right", va="bottom")
    ax.axhline(0, color=GRID, lw=1.0)
    ax.set_ylim(lo - 0.25 * span, max(0.0, 0.10 * span))
    ax.set_xticks(xs_); ax.set_xticklabels(labs, fontsize=7.5, color=INK_2)
    ax.set_ylabel("mean episode return")
    ax.set_title(f"Final return by strategy — {NET} (parameter count under each label)",
                 fontsize=10.5, loc="left", color=INK)
    fig.tight_layout()
    p = OUT / "strategy_comparison.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


# =============================================================== figure 3
def fig_fire_vs_band():
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    # The policy bars are the eval's fire_delivery_ratio, a WHEN-ACTIVE
    # ratio -- so the do-nothing reference must be fire_ratio_when_active_mean,
    # not fire_ratio_mean (all-steps), or the panel overstates the policy
    # advantage.
    panels = [("fire_ratio_mean", "fire demand delivered when active [%]"),
              ("violation_mean", "node-steps below the 25 m floor [%]")]
    for ax, (metric, title) in zip(axes, panels):
        _despine(ax)
        vals, cols, labs = [], [], []
        for key, lab in STRATEGIES:
            # scripts/eval_policy.py writes run_dir/eval_md_<set>.json
            v = np.nan
            for cand in ("eval_md_eval.json", "eval_md_stress.json", "eval_summary.json"):
                ev = run_dir(NET, key) / cand
                if ev.exists():
                    d = json.loads(ev.read_text(encoding="utf-8"))
                    # The eval writer nests everything under "results" with its
                    # own names; other writers use "metrics"/"summary" and the
                    # baseline vocabulary. Try all of them.
                    d = d.get("results", d.get("metrics", d.get("summary", d)))
                    alias = {"fire_ratio_mean": ("fire_ratio_mean", "fire_ratio",
                                                 "fire_delivery_ratio"),
                             "violation_mean": ("violation_mean", "violation",
                                                "pressure_violation_rate")}
                    for k in alias.get(metric, (metric, metric.replace("_mean", ""))):
                        if d.get(k) is not None:
                            v = float(d[k])
                            break
                    break
            vals.append(v * 100.0 if not np.isnan(v) else np.nan)
            cols.append(COLOR[key]); labs.append(lab.split("\n")[0])
        xs_ = np.arange(len(vals), dtype=float)
        ax.bar(xs_, vals, width=0.55, color=cols, linewidth=0)
        for x, v in zip(xs_, vals):
            if not np.isnan(v):
                ax.annotate(f"{v:.1f}", xy=(x, v), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.5, color=INK)
        r = do_nothing(NET, "fire_ratio_when_active_mean"
                       if metric == "fire_ratio_mean" else metric)
        if r is not None:
            ax.axhline(r * 100.0, color=REF, lw=1.5, ls=(0, (5, 3)))
            ax.annotate(f"design alone {r*100:.1f}", xy=(0.02, r * 100.0),
                        xycoords=("axes fraction", "data"), xytext=(0, 3),
                        textcoords="offset points", fontsize=6.5, color=REF, ha="left")
        if all(np.isnan(v) for v in vals):
            ax.text(0.5, 0.5, "awaiting evaluation", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8.5, color=INK_2)
        ax.set_xticks(xs_)
        ax.set_xticklabels(labs, fontsize=7, color=INK_2, rotation=20, ha="right")
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    fig.suptitle(f"What each strategy trades — {NET}", fontsize=10.5, x=0.008,
                 ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = OUT / "fire_vs_band.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


def main() -> int:
    p1, n = fig_training_curves()
    p2 = fig_strategy_comparison()
    p3 = fig_fire_vs_band()
    for p in (p1, p2, p3):
        print(f"wrote {p.relative_to(ROOT)}  ({p.stat().st_size/1e3:.0f} kB)")
    print(f"strategies with training data: {n}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
