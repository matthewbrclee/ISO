# Notebook cell 53, copied as-is for reading. Cells share global variables, so this file does not run alone.

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
import datetime, re as _re
REPORT_DIR = "/content/drive/MyDrive/ISO/reports" if os.path.isdir("/content/drive/MyDrive") else "reports"
os.makedirs(REPORT_DIR, exist_ok=True)
INK, ORANGE, GREY, LINE = "#0A0A12", "#ED6822", "#55555F", "#E2E2E8"
S_ = shots_df[shots_df.zone.notna()].copy() if "zone" in shots_df else shots_df.iloc[0:0].copy()
_game = GAME_NAME.replace("_", " ")
_num_s = f"#{ATHLETE_NUMBER}" if globals().get("ATHLETE_NUMBER") else ""
_fname = os.path.join(REPORT_DIR, _re.sub(r"[^A-Za-z0-9]+", "_", f"{ATHLETE_NAME} {_game}").strip("_") + ".pdf")
if not len(S_):
    print("No measured shots for the athlete, so no report was made.")
else:
    fga, fgm = len(S_), int(S_.made.sum())
    is3 = S_.zone.astype(str).str.contains("3")
    tpa, tpm = int(is3.sum()), int((is3 & S_.made).sum())
    efg = (fgm + 0.5 * tpm) / fga * 100
    pct = lambda m, a: f"{100 * m / a:.1f}%" if a else "–"
    n_rev = int(S_.get("reviewed", pd.Series(False, index=S_.index)).sum())
    n_sb = int((S_.get("src", pd.Series("", index=S_.index)) == "scoreboard").sum())
    if "auto_shots" in globals() and "sb_side" in auto_shots.columns:
        n_sb = int(auto_shots[auto_shots.sid.isin(S_.sid) & auto_shots.sb_side.notna()].shape[0])
    def grp(col):
        t = S_.assign(m=S_.made.astype(int)).groupby(col).agg(a=("m", "size"), mk=("m", "sum"))
        return [(str(k), int(r.mk), int(r.a), pct(r.mk, r.a) + (" *" if r.a < 8 else "")) for k, r in t.sort_values("a", ascending=False).iterrows()]
    with PdfPages(_fname) as pdf:
        fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor("white")
        fig.text(0.07, 0.955, "ISO", fontsize=20, fontweight="bold", color=INK)
        fig.text(0.16, 0.958, "Film-verified shooting report", fontsize=10, color=GREY)
        fig.add_artist(matplotlib.lines.Line2D([0.07, 0.93], [0.94, 0.94], color=ORANGE, lw=3))
        fig.text(0.07, 0.885, f"{ATHLETE_NAME} {_num_s}", fontsize=26, fontweight="bold", color=INK)
        fig.text(0.07, 0.858, f"{_game} · {fga} field-goal attempts charted", fontsize=11, color=GREY)
        tiles = [("FG", pct(fgm, fga), f"{fgm} of {fga}"), ("3PT", pct(tpm, tpa), f"{tpm} of {tpa}"), ("eFG%", f"{efg:.1f}%", "counts 3s as 1.5"),
                 ("OPEN", pct(int(S_[S_.status == 'open'].made.sum()), int((S_.status == 'open').sum())), f"{int((S_.status == 'open').sum())} shots")]
        for i, (lab, big, small) in enumerate(tiles):
            x = 0.07 + i * 0.218
            fig.add_artist(matplotlib.patches.FancyBboxPatch((x, 0.735), 0.2, 0.095, boxstyle="round,pad=0.005,rounding_size=0.01", fc="#F5F5F7", ec="none"))
            fig.text(x + 0.015, 0.805, lab, fontsize=8, fontweight="bold", color=GREY)
            fig.text(x + 0.015, 0.765, big, fontsize=19, fontweight="bold", color=INK)
            fig.text(x + 0.015, 0.745, small, fontsize=8, color=GREY)
        ax = fig.add_axes([0.05, 0.33, 0.48, 0.38])
        for ln in half_court_lines():
            ax.plot(ln[:, 1], ln[:, 0], color="#9A9AA6", lw=1)
        mk, ms = S_[S_.made], S_[~S_.made]
        ax.scatter(mk.y_ft, mk.x_ft, c=ORANGE, s=70, edgecolor="white", zorder=5, label=f"Made ({len(mk)})")
        ax.scatter(ms.y_ft, ms.x_ft, c="#9A9AA6", marker="x", s=55, linewidths=2, zorder=5, label=f"Missed ({len(ms)})")
        ax.set_xlim(-2, 52); ax.set_ylim(49, -3); ax.set_aspect("equal"); ax.axis("off")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=9)
        def table_at(y, title, rows):
            fig.text(0.58, y, title, fontsize=9, fontweight="bold", color=GREY)
            for k, (name, m_, a_, p_) in enumerate(rows[:6]):
                yy = y - 0.024 * (k + 1)
                fig.text(0.58, yy, name, fontsize=9.5, color=INK)
                fig.text(0.82, yy, f"{m_}/{a_}", fontsize=9.5, color=INK, ha="right")
                fig.text(0.93, yy, p_, fontsize=9.5, color=INK, ha="right", fontweight="bold")
            return y - 0.024 * (min(len(rows), 6) + 1) - 0.02
        y = table_at(0.70, "BY ZONE", grp("zone"))
        y = table_at(y, "OPEN VS CONTESTED", grp("status"))
        y = table_at(y, "SHOT TYPE", grp("shot_type"))
        fig.text(0.07, 0.30, "EVERY SHOT (video time, so any shot can be checked on the film)", fontsize=9, fontweight="bold", color=GREY)
        for k, r in enumerate(S_.sort_values("t").itertuples()):
            if k >= 30:
                fig.text(0.07, 0.275 - 0.017 * 10, f"... and {len(S_) - 30} more", fontsize=8, color=GREY); break
            col, row = divmod(k, 10)
            fig.text(0.07 + col * 0.29, 0.275 - 0.017 * row,
                     f"{int(r.t // 60)}:{r.t % 60:04.1f}  {'MADE' if r.made else 'miss'}  {r.zone}, {r.status}", fontsize=7.5, color=INK if r.made else GREY)
        fig.add_artist(matplotlib.lines.Line2D([0.07, 0.93], [0.075, 0.075], color=LINE, lw=1))
        fig.text(0.07, 0.055, f"How it was verified: {n_rev} of {fga} shots checked by a person against the film; {n_sb} makes confirmed by the scoreboard; "
                 f"the rest are automatic.  * = fewer than 8 attempts.", fontsize=7.5, color=GREY, wrap=True)
        fig.text(0.07, 0.035, f"Charted by ISO from game film · @statsbyiso · {datetime.date.today():%b %d, %Y}", fontsize=7.5, color=GREY)
        pdf.savefig(fig); plt.close(fig)
    print(f"Report saved: {_fname}")
    try:
        from google.colab import files as _cf
        _cf.download(_fname)
    except Exception:
        pass
