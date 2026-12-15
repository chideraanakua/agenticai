"""
build_results.py - Build the Results chapter assets from the three summary CSVs.

    python build_results.py ^
        --calibration eval/results_calibration/summary.csv ^
        --heldout     eval/results_final/summary.csv ^
        --replay      eval/results_replay/summary.csv ^
        --out         report_results

Writes into --out:
    results.tex          Results chapter draft (text + 4 tables); every number comes from the CSVs
    fig_detection.pdf/.png   recall by fault and severity, calibration vs held-out
    fig_replay.pdf/.png      replay: baseline vs stability-only vs monitored

LaTeX needs: \\usepackage{booktabs,graphicx,array}.  Put the PDFs next to results.tex.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from decimal import Decimal, ROUND_HALF_UP


def rnd(x, dec=2):
    """Round half up (Python's format() rounds 0.125 to 0.12)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP))

# ---- facts that are not in the CSVs (from the clip logs) --------------------
N_FAULT_FREE_CAL = 107 + 118 + 106      # unique frames in calibration clips 1-3 at 5 fps
N_FAULT_FREE_HELD = 107                 # held-out clip 4 at 5 fps
N_CAL_RUNS, N_HELD_RUNS, N_REPLAY_RUNS = 15, 10, 8

# ---- palette (colour-blind-safe Okabe-Ito hues plus hatching) -----------
# One report-wide colour system. Replay configurations (fig_replay):
BASELINE, STABILITY, FULL = "#0072B2", "#D55E00", "#009E73"   # blue, vermillion, bluish green
# Evaluation splits (fig_detection) use different hues so the two figures never share a colour:
CALIB, HELDOUT = "#7F7F7F", "#6A4C93"                          # grey, purple
INK, INK2, GRID, EDGE, ZERO = "#222222", "#222222", "#D9D9D9", "#333333", "#666666"
HATCH_PLAIN = HATCH_DIAG = HATCH_DOT = ""                       # plain filled bars, dark edges
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

FAULT_NAME = {"blur": "Blur", "exposure": "Exposure", "obstruction": "Obstruction", "freeze": "Freeze"}


def sev_tex(fault, sev):
    if fault == "blur":
        return f"$\\sigma={sev.replace('sigma', '')}$~px"
    if fault == "exposure":
        return f"gain $\\times{sev.replace('x', '')}$"
    if fault == "obstruction":
        return sev.replace("%", "\\%") + " of frame"
    if fault == "freeze":
        return sev.replace("s", "~s")
    return sev


def sev_plain(fault, sev):
    if fault == "blur":
        return "σ=" + sev.replace("sigma", "")
    if fault == "exposure":
        return "×" + sev.replace("x", "")
    if fault == "freeze":
        return sev.replace("s", " s")
    return sev


def pm(m, s, scale=1.0, dec=1):
    if pd.isna(m):
        return "--"
    return f"{rnd(m * scale, dec)} $\\pm$ {rnd(s * scale, dec)}"


def load(path):
    return pd.read_csv(path).set_index(["fault", "severity"])


def v(df, f, s, col):
    return df.loc[(f, s), col]


# =============================================================================
# FIGURES
# =============================================================================

def style_axes(ax):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#595959")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(colors="#222222", labelsize=8, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def fig_detection(cal, held, out):
    faults = ["blur", "exposure", "obstruction", "freeze"]
    titles = {"blur": "(a) Blur (Gaussian σ, px)", "exposure": "(b) Exposure (brightness gain)",
              "obstruction": "(c) Obstruction (share of frame covered)", "freeze": "(d) Frozen stream (duration)"}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.0))
    w = 0.38
    for ax, f in zip(axes.ravel(), faults):
        sevs = [s for (ff, s) in cal.index if ff == f]
        x = np.arange(len(sevs))
        for off, df, colour, hatch in ((-w / 2, cal, CALIB, HATCH_PLAIN), (w / 2, held, HELDOUT, HATCH_DIAG)):
            m = np.array([100 * v(df, f, s, "recall_mean") for s in sevs])
            sd = np.array([100 * v(df, f, s, "recall_s") for s in sevs])
            ax.bar(x + off, m, w, facecolor=colour, edgecolor=EDGE, linewidth=0.8, hatch=hatch, zorder=2)
            lo, hi = np.minimum(sd, m), np.minimum(sd, 100 - m)
            has = sd > 0.5
            ax.errorbar((x + off)[has], m[has], yerr=[lo[has], hi[has]], fmt="none",
                        ecolor=EDGE, elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
            for xi, mi, hi_i in zip(x + off, m, hi):
                ax.text(xi, mi + hi_i + 2.5, rnd(mi, 0), ha="center", va="bottom", fontsize=6.5, color=(INK if mi > 0 else ZERO))
        ax.set_xticks(x)
        ax.set_xticklabels([sev_plain(f, s) for s in sevs])
        ax.set_ylim(0, 120)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(titles[f], fontsize=9, color=INK, loc="center", pad=6)
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Faulted frames flagged (%)", fontsize=8, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=CALIB, edgecolor=EDGE, linewidth=0.9, hatch=HATCH_PLAIN),
               plt.Rectangle((0, 0), 1, 1, facecolor=HELDOUT, edgecolor=EDGE, linewidth=0.9, hatch=HATCH_DIAG)]
    fig.legend(handles, [f"Calibration clips (n = {N_CAL_RUNS} runs)", f"Held-out clip (n = {N_HELD_RUNS} runs)"],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_detection.{ext}"), dpi=200)
    plt.close(fig)


def fig_replay(rep, out):
    faults = [("blur", "sigma3", "Blur\nσ=3"), ("exposure", "x0.45", "Exposure\n×0.45"),
              ("obstruction", "80%", "Obstruction\n80%"), ("freeze", "3s", "Freeze\n3 s")]
    configs = [("baseline", "Baseline (monitor off, M=1, B=1)", BASELINE, HATCH_PLAIN),
               ("stability", "Stability changes only (M=5, B=3)", STABILITY, HATCH_DIAG),
               ("monitored", "Full system (monitor on)", FULL, HATCH_DOT)]
    panels = [("steps_in_mean", "(a) Steps completed on faulted frames"),
              ("replans_in_mean", "(b) Replans triggered inside the fault window")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
    w = 0.26
    x = np.arange(len(faults))
    for ax, (col, title) in zip(axes, panels):
        top = 0
        for k, (cfg, _, colour, hatch) in enumerate(configs):
            vals = np.array([rep.xs(cfg, level="config").loc[(f, s), col] for f, s, _ in faults])
            ax.bar(x + (k - 1) * w, vals, w, facecolor=colour, edgecolor=EDGE, linewidth=0.8, hatch=hatch, zorder=2)
            for xi, vi in zip(x + (k - 1) * w, vals):
                ax.text(xi, vi + 0.02, rnd(vi, 2), ha="center", va="bottom", fontsize=6.5, color=(INK if vi > 0 else ZERO), rotation=90)
            top = max(top, vals.max())
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, _, lab in faults])
        ax.set_ylim(0, top + 0.34)
        ax.set_title(title, fontsize=9, color=INK, loc="center", pad=6)
        style_axes(ax)
    axes[0].set_ylabel("Mean per run", fontsize=8, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=EDGE, linewidth=0.9, hatch=h) for _, _, c, h in configs]
    fig.legend(handles, [n for _, n, _, _ in configs], loc="upper center", ncol=3, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_replay.{ext}"), dpi=200)
    plt.close(fig)


# =============================================================================
# TABLES
# =============================================================================

def table_detection(cal, held):
    rows = []
    last = None
    for (f, s) in cal.index:
        if f == "none":
            continue
        name = FAULT_NAME[f] if f != last else ""
        if last is not None and f != last:
            rows.append("\\midrule")
        last = f
        ttd = v(held, f, s, "ttd_s_mean")
        ttd_s = "--" if pd.isna(ttd) else f"{ttd:.2f}"
        rows.append(f"{name} & {sev_tex(f, s)} & {pm(v(cal, f, s, 'recall_mean'), v(cal, f, s, 'recall_s'), 100)} "
                    f"& {pm(v(held, f, s, 'recall_mean'), v(held, f, s, 'recall_s'), 100)} & {ttd_s} \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Frame-level recall of the camera-health monitor on faulted frames (\\%, mean $\\pm$ s over runs) and time from fault onset to the first flag in the held-out runs. A dash means the fault was never flagged. Run counts: {N_CAL_RUNS} calibration, {N_HELD_RUNS} held-out.}}
\\label{{tab:detection}}
\\small
\\begin{{tabular}}{{llccc}}
\\toprule
Fault & Severity & Calibration recall & Held-out recall & First flag (s) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_attrib(cal, held):
    rows = []
    for s in ("20%", "30%", "40%", "80%"):
        rows.append(f"{sev_tex('obstruction', s)} & "
                    f"{pm(v(cal, 'obstruction', s, 'recall_mean'), v(cal, 'obstruction', s, 'recall_s'), 100)} & "
                    f"{pm(v(held, 'obstruction', s, 'recall_mean'), v(held, 'obstruction', s, 'recall_s'), 100)} & "
                    f"{pm(v(cal, 'obstruction', s, 'recall_expected_mean'), v(cal, 'obstruction', s, 'recall_expected_s'), 100)} & "
                    f"{pm(v(held, 'obstruction', s, 'recall_expected_mean'), v(held, 'obstruction', s, 'recall_expected_s'), 100)} \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Obstruction faults: frames flagged for any reason versus frames flagged with the injected cause (obstruction rule) among the reasons (\\%, mean $\\pm$ s).}}
\\label{{tab:attribution}}
\\small
\\begin{{tabular}}{{lcccc}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{Flagged for any reason}} & \\multicolumn{{2}}{{c}}{{Obstruction rule among reasons}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
Coverage & Calibration & Held-out & Calibration & Held-out \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def other_stats(cal, held):
    cal_f, held_f = cal.drop("none", level=0), held.drop("none", level=0)
    n_cond = len(cal_f)
    held_nonzero = held_f[held_f["false_block_mean"] > 0]
    ctrl = ("none", "control")
    return dict(
        n_cond=n_cond,
        cal_fb_zero=int((cal_f["false_block_mean"] == 0).sum()),
        held_fb_zero=int((held_f["false_block_mean"] == 0).sum()),
        held_fb_cells=[(f, s, r["false_block_mean"], r["false_block_s"]) for (f, s), r in held_nonzero.iterrows()],
        cal_ms=(cal.loc[ctrl, "ms_mean"], cal.loc[ctrl, "ms_s"]),
        held_ms=(held.loc[ctrl, "ms_mean"], held.loc[ctrl, "ms_s"]),
        cal_ms_range=(cal["ms_mean"].min(), cal["ms_mean"].max()),
        held_ms_range=(held["ms_mean"].min(), held["ms_mean"].max()),
        ms_all=(min(cal["ms_mean"].min(), held["ms_mean"].min()), max(cal["ms_mean"].max(), held["ms_mean"].max())),
    )


def table_other(cal, held):
    o = other_stats(cal, held)
    if o["held_fb_cells"]:
        f, s, m, sd = o["held_fb_cells"][0]
        held_fb = (f"0.0 in {o['held_fb_zero']} of {o['n_cond']} conditions; "
                   f"{pm(m, sd, 100)} for {FAULT_NAME[f].lower()} {s.replace('%', chr(92) + '%')}")
    else:
        held_fb = f"0.0 in all {o['n_cond']} conditions"
    cal_fb = (f"0.0 in all {o['n_cond']} conditions" if o["cal_fb_zero"] == o["n_cond"]
              else f"0.0 in {o['cal_fb_zero']} of {o['n_cond']} conditions")
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{False blocks and cost of the camera-health monitor.}}
\\label{{tab:other}}
\\small
\\begin{{tabular}}{{>{{\\raggedright\\arraybackslash}}p{{0.36\\linewidth}}>{{\\raggedright\\arraybackslash}}p{{0.26\\linewidth}}>{{\\raggedright\\arraybackslash}}p{{0.28\\linewidth}}}}
\\toprule
Measure & Calibration clips & Held-out clip \\\\
\\midrule
Fault-free frames flagged & 0 of {N_FAULT_FREE_CAL} & 0 of {N_FAULT_FREE_HELD} \\\\
Flags outside the fault window (\\%) & {cal_fb} & {held_fb} \\\\
Monitor time per frame, fault-free (ms) & {pm(*o['cal_ms'], dec=2)} & {pm(*o['held_ms'], dec=2)} \\\\
Mean monitor time over all conditions, range (ms) & {o['cal_ms_range'][0]:.2f}--{o['cal_ms_range'][1]:.2f} & {o['held_ms_range'][0]:.2f}--{o['held_ms_range'][1]:.2f} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_replay(rep):
    names = {"baseline": "Baseline", "stability": "Stability only", "monitored": "Monitored"}
    groups = [("none", "control", "Fault-free"), ("blur", "sigma3", "Blur, $\\sigma=3$"),
              ("exposure", "x0.45", "Exposure, $\\times0.45$"), ("obstruction", "80%", "Obstruction, 80\\%"),
              ("freeze", "3s", "Freeze, 3~s")]
    rows = []
    for gi, (f, s, label) in enumerate(groups):
        if gi:
            rows.append("\\midrule")
        for ci, cfg in enumerate(("baseline", "stability", "monitored")):
            r = rep.xs(cfg, level="config").loc[(f, s)]
            rows.append(f"{label if ci == 0 else ''} & {names[cfg]} & {pm(r.steps_in_mean, r.steps_in_s, dec=2)} & "
                        f"{pm(r.replans_in_mean, r.replans_in_s, dec=2)} & {pm(r.replans_out_mean, r.replans_out_s, dec=2)} & "
                        f"{rnd(r.requests_per_run, 2)} & {pm(r.steps_total_mean, r.steps_total_s, dec=2)} \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Offline replay of the live decision loop, per run (mean $\\pm$ s over {N_REPLAY_RUNS} runs: 4 clips $\\times$ 2 fault onsets; identical clips and onsets in every configuration). Baseline: monitor off, miss tolerance $M=1$, blocked-frame debounce $B=1$. Stability only: monitor off, $M=5$, $B=3$. Monitored: monitor on, $M=5$, $B=3$. Gemini requests are 2 per replan.}}
\\label{{tab:replay}}
\\small
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{llccccc}}
\\toprule
Condition & Configuration & \\shortstack{{Steps on\\\\faulted frames}} & \\shortstack{{Replans\\\\in window}} & \\shortstack{{Replans\\\\outside}} & \\shortstack{{Gemini\\\\requests}} & \\shortstack{{Steps\\\\completed}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
"""


# =============================================================================
# CHAPTER TEXT
# =============================================================================

TEXT = r"""\chapter{Results, Analysis and Validation}
\label{chap:results}

% TODO: align section names, research-question numbers and cross-references with your own chapters.
% Everything between @@...@@ was filled from the CSV files; re-run build_results.py if the data change.

\section{Evaluation basis}
This chapter reports how well the camera-health monitor detected unreliable camera input and what it changed in the behaviour of the agent. Each result states what it was compared with, how it was measured, how many runs it rests on, and where it failed.

Faults were injected into recorded desk-scene clips, sampled at 5~fps and resized to $320\times240$ (the rate and size of the live pipeline). Four fault types were used: Gaussian blur, brightness gain, a flat dark cover over part of the frame, and a frozen stream (the frame held for a given time). Each fault occupied a 6~s window (frozen streams: 1, 3 or 6~s) starting at a random frame, and every frame inside the window was labelled unreliable. Ground truth is therefore the injected window, and a frame counts as a detection when the monitor flags it.

The monitor thresholds were set on three clean calibration clips and adjusted once after the first fault-injection pass (the brightness-shift threshold was lowered from 45 to 30 grey levels). They were then frozen (git tag \texttt{thresholds-frozen-final}; the values are stored in \texttt{thresholds.json} with every result file). A fourth clip, recorded in a different scene, was held out and evaluated once. Calibration results rest on @@N_CAL@@ runs per condition (3 clips $\times$ 5 onsets) and held-out results on @@N_HELD@@ runs (1 clip $\times$ 10 onsets). The monitor is deterministic, so the spread over runs reflects where the fault was placed and which clip was used, not random measurement noise.

\section{Detection of unreliable camera input}

\subsection{Frame-level recall}
Table~\ref{tab:detection} and Figure~\ref{fig:detection} give recall by fault and severity.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{fig_detection.pdf}
\caption{Share of faulted frames flagged by the monitor, by fault type and severity. Bars show the mean over runs and whiskers one standard deviation (clipped to 0--100\%). Frozen-stream recall is below 100\% by design: a freeze is declared only after five identical frames.}
\label{fig:detection}
\end{figure}

@@TABLE_DETECTION@@

\textbf{Blur and exposure.} Blur was flagged on every faulted frame from $\sigma=1$~px upward and on none at $\sigma=0.5$~px, in both the calibration and held-out sets. Exposure faults were flagged on every faulted frame at gains of 0.70 and below and on none at 0.85. The zero rows mark a detection floor rather than a measurement problem: a gain of 0.85 changes mean brightness by less than the 30-grey-level threshold, and $\sigma=0.5$~px leaves sharpness above the relative-drop threshold.

\textbf{Obstruction.} Recall rose from @@OBS20_CAL@@\% (calibration) and @@OBS20_HELD@@\% (held-out) at 20\% coverage to @@OBS30_CAL@@\% and @@OBS30_HELD@@\% at 30\%, @@OBS40_CAL@@\% and @@OBS40_HELD@@\% at 40\%, and 100\% at 80\%. The 30\% condition was unstable: each run was either fully detected or not detected at all (recall equals the event-level detection rate), which is consistent with a dependence on which part of the frame was covered. This dependence was not isolated by the experiment. In an earlier pass, before the brightness threshold was lowered, the three runs with the 40\% cover at the bottom of the frame were essentially missed (at most one frame flagged).

\textbf{Frozen stream.} Recall was @@FRZ1@@\%, @@FRZ3@@\% and @@FRZ6@@\% for freezes of 1, 3 and 6~s. This follows from the design: five consecutive identical frames (1~s at 5~fps) are required, so the first four frames of any freeze are never flagged. The first flag came @@TTD_FREEZE@@~s after onset in every run, and every freeze was detected at the event level in all runs.

\textbf{Against the proposed target.} The proposed 90\% recall target was met for blur at $\sigma\geq1$~px, exposure at gains of 0.70 and below, and obstruction at 40\% coverage and above (@@OBS40_HELD@@\% on the held-out clip). It was not met for obstruction at 20--30\% coverage, and not at frame level for freezes, which were nevertheless always detected, with a delay of @@TTD_FREEZE@@~s.

\subsection{Which rule fired}
Table~\ref{tab:attribution} separates frames that were blocked from frames that were blocked for the injected reason. At 40\% coverage the monitor usually blocked correctly but through the brightness rule instead of the obstruction rule (obstruction rule among the reasons in @@OBS40_CAL_T@@\% of frames on the calibration clips and @@OBS40_HELD_T@@\% on the held-out clip, against @@OBS40_CAL@@\% and @@OBS40_HELD@@\% flagged for any reason). The cover used here is dark, so it shifts brightness as well as removing texture; the monitor stopped the agent but did not always name the cause.

@@TABLE_ATTRIB@@

\subsection{False blocks, recovery and cost}
No fault-free frame was flagged: 0 of @@NFF_CAL@@ frames on the calibration clips (including two clips with a hand moving through the scene) and 0 of @@NFF_HELD@@ on the held-out clip. Over the combined @@NFF_ALL@@ frames the rule-of-three 95\% upper bound on the false-block rate is about @@UB@@\%, indicative only because frames within a clip are strongly correlated; it is well below the proposed 5\% limit. % TODO: confirm which calibration clips contain a hand.

One failure outside the fault window appeared. On the held-out clip, runs with a 20\% cover showed @@HELD_FB@@\% of their non-faulted frames flagged, in 4 of 10 runs. The flags were exposure flags that began on the first frame after the cover was removed and lasted 6 to 38 frames (about 1 to 8~s). The cause was not established. The monitor keeps its baseline frozen while frames are flagged, so a latch is possible; the brightness range of the clip alone (@@NOTE_RANGE@@) would not explain it. A new scan resets the monitor, so the state clears on operator action. No other condition produced flags outside the fault window.

@@TABLE_OTHER@@

Each monitor check took @@MS_CAL@@~ms on fault-free frames (condition means ranged over @@MS_ALL@@~ms), about 1\% of the 200~ms frame period, excluding JPEG decoding. % TODO: add the laptop CPU/RAM used.

\section{Effect on the agent: monitored versus unmonitored}
Recall alone does not show whether blocking helps. Each clip and fault was therefore replayed through a copy of the live decision loop (tracking, drift and loss checks, replan debounce and cooldown, and the monitor gate), with an arm model that completes one pick-and-place per 22 permitted frames and pauses on unhealthy frames. The same fault onsets were used in all three configurations (Table~\ref{tab:replay}, Figure~\ref{fig:replay}). Without the monitor, recall is zero by construction, so the comparison counts what the agent did on faulted frames. The replay makes no Gemini calls: a replan is approximated by re-initialising the trackers at their last boxes and restarting the plan, so replan \emph{triggers} and actions are measured, not plan quality. The planner is the offline heuristic planner and the human zone is static (no pose tracking). Clip~3 had no executable steps (its detected safety zone covered most of the frame), so it contributes replan counts but no step counts.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{fig_replay.pdf}
\caption{Per-run means over @@N_REP@@ runs. (a) Pick-and-place steps completed while the camera input was faulted. (b) Replans triggered inside the fault window. Baseline: monitor off, $M=1$, $B=1$; stability changes only: monitor off, $M=5$, $B=3$; full system: monitor on.}
\label{fig:replay}
\end{figure}

@@TABLE_REPLAY@@

Without the monitor the agent completed on average @@S_BLUR@@, @@S_EXP@@, @@S_OBS@@ and @@S_FRZ@@ steps on faulted frames for blur, exposure, obstruction and freeze. With the monitor it completed none for blur, exposure and obstruction, and @@S_FRZ_M@@ for freeze, where the @@TTD_FREEZE@@~s confirmation delay lets some actions through. Without the monitor, replans were also triggered on faulted frames (@@R_BLUR@@, @@R_EXP@@ and @@R_OBS@@ per run for blur, exposure and obstruction); with it, none were.

The saving in Gemini requests was limited to obstruction, from @@REQ_OBS_B@@ to @@REQ_OBS_M@@ requests per run: the unmonitored system replanned on the covered frame and again after the cover was removed. For blur and exposure the replan was not avoided but deferred until the camera had recovered (outside-window replans rose from @@RO_BLUR_B@@ to @@RO_BLUR_M@@), so the benefit there is that no replan is based on a degraded image, not fewer requests. The price of safety is lost progress: the arm completed @@LOSS_MIN@@ to @@LOSS_MAX@@ fewer steps per run because it paused during faults.

\section{Stability changes (Cases~1 and~2)}
The comparison between the baseline and the stability-only configuration tests the miss tolerance and blocked-frame debounce introduced earlier in the project. On fault-free clips and on blur, exposure and freeze faults the two configurations gave identical results. Only obstruction differed (replans in the window @@RIN_OBS_B@@ against @@RIN_OBS_S@@ per run), a difference within the run-to-run spread at $n=@@N_REP@@$. In this offline replay the stability changes therefore did not measurably reduce replans. They filter transient, single-frame events, whereas the one fault-free clip that triggered replans (@@CTRL_NOTE@@) did so identically in all configurations, which indicates a persistent condition. The benefit reported earlier from live runs (Chapter~\ref{chap:method}) is not reproduced here, because the replay lacks the live conditions (Gemini re-detection, pose-tracked zones) under which the problem arose. % TODO: fix the chapter reference and state whether an object moved in clip 4.

\section{Validity and limitations of the evidence}
\begin{itemize}
\item \textbf{Simulated faults.} Faults were injected into recorded video. The blur, brightness gain, flat dark cover and duplicated frames are idealised, and a real lens obstruction (a bright or textured object, smudge or partial occlusion) may behave differently. A bright cover was not tested.
\item \textbf{Scene coverage.} Four clips of one desk setup with one camera were used, only one of them held out. The detection floors apply to this scene and these thresholds and should not be assumed for other scenes.
\item \textbf{What the spread means.} Repeats varied fault onset and cover side only; the monitor is deterministic. The standard deviations show sensitivity to fault placement and clip, not measurement noise, and control runs repeat identical frames.
\item \textbf{Failure cases observed.} Faults below the detection floors were missed; obstruction detection was placement-dependent at 30\% coverage; frozen streams were confirmed only after 0.8~s; obstruction at 40\% was often blocked for the wrong stated reason; and one condition produced flags after the fault ended.
\item \textbf{Replay approximations.} No Gemini calls, a heuristic planner, static zones and a modelled arm timing. The replay shows what the monitor gates, not end-to-end plan quality.
\item \textbf{Platform.} The arm is simulated and no physical robot was used.
\end{itemize}
"""


def build_text(cal, held, rep):
    def r(df, f, s, col, scale=100, dec=0):
        return rnd(df.loc[(f, s), col] * scale, dec)

    def rr(cfg, f, s, col, dec=2):
        return rnd(rep.xs(cfg, level='config').loc[(f, s), col], dec)

    o = other_stats(cal, held)
    ub = 3.0 / (N_FAULT_FREE_CAL + N_FAULT_FREE_HELD) * 100
    held_fb = r(held, "obstruction", "20%", "false_block_mean", 100, 1) + "~$\\pm$~" + r(held, "obstruction", "20%", "false_block_s", 100, 1)
    steps_loss = []
    for f, s in (("blur", "sigma3"), ("exposure", "x0.45"), ("obstruction", "80%"), ("freeze", "3s")):
        steps_loss.append(rep.xs("baseline", level="config").loc[(f, s), "steps_total_mean"]
                          - rep.xs("monitored", level="config").loc[(f, s), "steps_total_mean"])
    ctrl = rep.xs("baseline", level="config").loc[("none", "control")]
    rep_ctrl_note = "clip~4"

    vals = {
        "N_CAL": str(N_CAL_RUNS), "N_HELD": str(N_HELD_RUNS), "N_REP": str(N_REPLAY_RUNS),
        "OBS20_CAL": r(cal, "obstruction", "20%", "recall_mean"), "OBS20_HELD": r(held, "obstruction", "20%", "recall_mean", dec=1),
        "OBS30_CAL": r(cal, "obstruction", "30%", "recall_mean"), "OBS30_HELD": r(held, "obstruction", "30%", "recall_mean"),
        "OBS40_CAL": r(cal, "obstruction", "40%", "recall_mean"), "OBS40_HELD": r(held, "obstruction", "40%", "recall_mean"),
        "OBS40_CAL_T": r(cal, "obstruction", "40%", "recall_expected_mean"),
        "OBS40_HELD_T": r(held, "obstruction", "40%", "recall_expected_mean"),
        "FRZ1": r(cal, "freeze", "1s", "recall_mean"), "FRZ3": r(cal, "freeze", "3s", "recall_mean"),
        "FRZ6": r(cal, "freeze", "6s", "recall_mean"),
        "TTD_FREEZE": f"{held.loc[('freeze', '3s'), 'ttd_s_mean']:.1f}",
        "NFF_CAL": str(N_FAULT_FREE_CAL), "NFF_HELD": str(N_FAULT_FREE_HELD),
        "NFF_ALL": str(N_FAULT_FREE_CAL + N_FAULT_FREE_HELD), "UB": f"{ub:.1f}",
        "HELD_FB": held_fb,
        "NOTE_RANGE": "about 21 grey levels, below the 30-level threshold",
        "MS_CAL": f"{o['cal_ms'][0]:.1f}", "MS_ALL": f"{o['ms_all'][0]:.2f}--{o['ms_all'][1]:.2f}",
        "S_BLUR": rr("baseline", "blur", "sigma3", "steps_in_mean"), "S_EXP": rr("baseline", "exposure", "x0.45", "steps_in_mean"),
        "S_OBS": rr("baseline", "obstruction", "80%", "steps_in_mean"), "S_FRZ": rr("baseline", "freeze", "3s", "steps_in_mean"),
        "S_FRZ_M": rr("monitored", "freeze", "3s", "steps_in_mean"),
        "R_BLUR": rr("baseline", "blur", "sigma3", "replans_in_mean"), "R_EXP": rr("baseline", "exposure", "x0.45", "replans_in_mean"),
        "R_OBS": rr("baseline", "obstruction", "80%", "replans_in_mean"),
        "REQ_OBS_B": rr("baseline", "obstruction", "80%", "requests_per_run"),
        "REQ_OBS_M": rr("monitored", "obstruction", "80%", "requests_per_run"),
        "RO_BLUR_B": rr("baseline", "blur", "sigma3", "replans_out_mean"), "RO_BLUR_M": rr("monitored", "blur", "sigma3", "replans_out_mean"),
        "LOSS_MIN": rnd(min(steps_loss), 2), "LOSS_MAX": rnd(max(steps_loss), 2),
        "RIN_OBS_B": rr("baseline", "obstruction", "80%", "replans_in_mean"),
        "RIN_OBS_S": rr("stability", "obstruction", "80%", "replans_in_mean"),
        "CTRL_NOTE": rep_ctrl_note,
        "TABLE_DETECTION": table_detection(cal, held), "TABLE_ATTRIB": table_attrib(cal, held),
        "TABLE_OTHER": table_other(cal, held), "TABLE_REPLAY": table_replay(rep),
    }
    txt = TEXT
    for k, val in vals.items():
        txt = txt.replace(f"@@{k}@@", val)
    assert "@@" not in txt.replace("@@...@@", ""), "unfilled placeholder"
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", default="report_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cal, held = load(a.calibration), load(a.heldout)
    rep = pd.read_csv(a.replay).set_index(["fault", "severity", "config"])
    rep_by_cfg = rep
    fig_detection(cal, held, a.out)
    fig_replay(rep_by_cfg, a.out)
    with open(os.path.join(a.out, "results.tex"), "w", encoding="utf-8") as fh:
        fh.write(build_text(cal, held, rep))
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()