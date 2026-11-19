# ---------------------------------------------------------------------------------------------------------------
# NB11b_histogram_matching.py
# What it does: Optional preprocessing patch: per-scan scaling plus matching the follow-up scan's intensity histogram to the baseline's (tested offline only).
# How to use: paste into a new cell of notebooks/NB09_full_selfcontained.ipynb after its setup cells (1 -> 5b),
# unless the file says otherwise. Comments marked 1), 2), ... explain each step.
# ---------------------------------------------------------------------------------------------------------------
# ===== PATCH preprocess.py: add --norm volume_hm (per-volume scaling + match T2's intensity histogram to T1's) =====
P = '/content/ms_code/preprocess.py'
s = open(P).read()
assert 'def volume_scaler' in s, 'run the NB11 per-volume patch first'
if 'volume_hm' not in s:
    old_fn = '''def save(arr, path, size, is_mask=False):'''
    new_fn = '''def match_to(v_src, v_ref):
    """OUR CHANGE (--norm volume_hm): map the follow-up scan's intensities onto the baseline's using brain-voxel
    percentile landmarks (1, 5, 10, ..., 95, 99), piecewise linear, extrapolated linearly beyond both ends so
    bright new lesions above the 99th percentile keep their contrast instead of being clipped."""
    pct = [1] + list(range(5, 100, 5)) + [99]
    bs = v_src[v_src > 0.1 * np.percentile(v_src, 99)]; br = v_ref[v_ref > 0.1 * np.percentile(v_ref, 99)]
    if bs.size == 0 or br.size == 0:
        return v_src
    qs, qr = np.percentile(bs, pct), np.percentile(br, pct)
    if np.any(np.diff(qs) <= 0):
        return v_src                                            # degenerate histogram: leave unchanged
    out = np.interp(v_src, qs, qr)
    lo_slope = (qr[1] - qr[0]) / (qs[1] - qs[0]); hi_slope = (qr[-1] - qr[-2]) / (qs[-1] - qs[-2])
    out = np.where(v_src < qs[0], qr[0] + (v_src - qs[0]) * lo_slope, out)
    out = np.where(v_src > qs[-1], qr[-1] + (v_src - qs[-1]) * hi_slope, out)
    return out.astype(np.float32)


''' + old_fn
    s = s.replace(old_fn, new_fn, 1)
    s = s.replace('''ap.add_argument("--norm", choices=["slice", "volume"], default="slice",''',
                  '''ap.add_argument("--norm", choices=["slice", "volume", "volume_hm"], default="slice",''', 1)
    old_br = '''        if a.norm == "volume":
            f1, f2 = volume_scaler(v1), volume_scaler(v2)          # T1 and T2 each scaled once, over their own volume'''
    new_br = '''        if a.norm == "volume_hm":
            v2 = match_to(v2, v1)                                   # follow-up histogram matched to baseline
            f1 = f2 = volume_scaler(v1)                             # then ONE scaling (baseline's) for both scans
        elif a.norm == "volume":
            f1, f2 = volume_scaler(v1), volume_scaler(v2)          # T1 and T2 each scaled once, over their own volume'''
    assert old_br in s, 'volume branch not found - send me this error'
    s = s.replace(old_br, new_br, 1)
    open(P, 'w').write(s)
print('preprocess.py patched (volume_hm):', 'volume_hm' in open(P).read())
