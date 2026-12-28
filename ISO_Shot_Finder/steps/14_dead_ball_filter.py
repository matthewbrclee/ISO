# Notebook cell 34, copied as-is for reading. Cells share global variables, so this file does not run alone.

DROP_DEAD_BALL = True
DEAD_SHOTS = auto_shots.iloc[0:0].copy()
auto_shots["dead_note"] = ""
_cs = globals().get("CLOCK_SERIES") or []
def _rel_t(r):
    return float(r.t) if r.t == r.t else float(r.t_cross) - 1.0
if len(auto_shots) and len(_cs) >= 20 and np.mean([c for _, c in _cs]) > 0.15:
    _ct = np.array([t for t, _ in _cs]); _cc = np.array([c for _, c in _cs])
    def clock_ran(t0, t1):
        m = (_ct > t0) & (_ct <= t1)
        return bool(_cc[m].any()) if m.any() else None
    _ft = [e["t"] for e in globals().get("SB_EVENTS", []) if e.get("delta") == 1]
    drop = []
    for k, r in auto_shots.iterrows():
        if "check" in str(r.get("src_note", "")) or str(r.get("shot_kind", "")) == "free throw":
            continue
        t0 = _rel_t(r)
        live = clock_ran(t0 - 1.6, t0 + 0.6)
        if live is False:
            drop.append(k); auto_shots.at[k, "dead_note"] = "after the whistle (clock stopped)"
            continue
        if live and not bool(r.made):
            stopped_after = clock_ran(t0 + 0.9, t0 + 3.5) is False
            fts = [t for t in _ft if t0 < t <= t0 + 90]
            if stopped_after and len(fts) >= 2:
                drop.append(k); auto_shots.at[k, "dead_note"] = f"fouled on the shot ({len(fts)} free throws after): not an attempt"
    if DROP_DEAD_BALL and drop:
        DEAD_SHOTS = auto_shots.loc[drop].copy()
        auto_shots = auto_shots.drop(index=drop).reset_index(drop=True)
    print(f"Game clock read: {len(auto_shots)} live shots kept, {len(DEAD_SHOTS)} taken out.")
    for r in DEAD_SHOTS.itertuples():
        tt = _rel_t(r)
        print(f"   {int(tt // 60)}:{tt % 60:04.1f}  {r.dead_note}")
elif len(auto_shots):
    if _cs:
        print("The clock box didn't change enough to be the game clock (check the 2 'Game clock' clicks). Using the whistle in the audio instead.")
    # ---- fallback: the referee's whistle in the audio (a loud, pure tone around 2.5-4.5 kHz) ----
    import subprocess, wave
    WHISTLES = []
    try:
        _wav = "audio_16k.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", globals().get("ORIGINAL_VIDEO", VIDEO), "-vn", "-ac", "1", "-ar", "16000", _wav], check=True)
        with wave.open(_wav) as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
        n, hop = 1024, 512
        win = np.hanning(n).astype(np.float32)
        frames_ = np.lib.stride_tricks.sliding_window_view(a, n)[::hop] * win
        S = np.abs(np.fft.rfft(frames_, axis=1))
        fr_ = np.fft.rfftfreq(n, 1 / 16000)
        band = (fr_ >= 2500) & (fr_ <= 4500)
        pk = S[:, band].max(axis=1); tot = S[:, (fr_ >= 300) & (fr_ <= 7000)].sum(axis=1) + 1e-6
        tonal = (pk / tot > 0.08) & (pk > np.percentile(pk, 97))
        tt = np.arange(len(tonal)) * hop / 16000
        run0 = None
        for i, on in enumerate(np.r_[tonal, False]):
            if on and run0 is None:
                run0 = i
            elif not on and run0 is not None:
                if tt[min(i, len(tt) - 1)] - tt[run0] >= 0.2:
                    WHISTLES.append(float(tt[run0]))
                run0 = None
    except Exception as e:
        print("Couldn't read the audio (" + str(e)[:80] + "), so shots after the whistle aren't checked.")
    if WHISTLES:
        w = np.array(WHISTLES)
        n_fl = 0
        for k, r in auto_shots.iterrows():
            t0 = _rel_t(r)
            if ((w > t0 - 5.0) & (w < t0 - 0.4)).any():
                auto_shots.at[k, "dead_note"] = "a whistle blew just before: maybe after the whistle"
                n_fl += 1
        print(f"Heard {len(WHISTLES)} whistles; {n_fl} shots came right after one and will be flagged for you to check in step 9.")
    else:
        print("No game clock and no whistles found, so shots after the whistle can't be caught automatically.")
