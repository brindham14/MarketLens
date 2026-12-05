"""Ready-made chart patterns for the AI Pattern Finder page.
Run after update_data.py (it is called from there). Reads data/summary.json + data/candles/*.json, writes data/patterns.json.
Every pattern is found from a zig-zag of closing prices (swings of 5% or more) over the last 160 sessions.
"""
import json, os, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
N = 160          # sessions looked at
THR = 0.05       # zig-zag swing size


def zigzag(c, thr=THR):
    pts = []; ext = c[0]; ei = 0; d = 0
    for i in range(1, len(c)):
        x = c[i]
        if d == 0:
            if x >= c[0] * (1 + thr): pts.append((0, c[0], "L")); d = 1; ext = x; ei = i
            elif x <= c[0] * (1 - thr): pts.append((0, c[0], "H")); d = -1; ext = x; ei = i
        elif d == 1:
            if x > ext: ext = x; ei = i
            elif x <= ext * (1 - thr): pts.append((ei, ext, "H")); d = -1; ext = x; ei = i
        else:
            if x < ext: ext = x; ei = i
            elif x >= ext * (1 + thr): pts.append((ei, ext, "L")); d = 1; ext = x; ei = i
    if d != 0: pts.append((ei, ext, "H" if d == 1 else "L"))
    return pts


def clamp(v, a=0, b=1): return max(a, min(b, v))


def seq(pts, types):
    """All runs of consecutive swing points whose types match `types` (newest first)."""
    k = len(types); out = []
    for s in range(len(pts) - k, -1, -1):
        w = pts[s:s + k]
        if all(p[2] == t for p, t in zip(w, types)): out.append(w)
    return out


def double_bottom(c, pts, wide=False):
    n = len(c); best = None
    for L1, H, L2 in seq(pts, "LHL"):
        gap = L2[0] - L1[0]
        if wide != (gap >= 40) or gap < 8: continue
        diff = abs(L2[1] / L1[1] - 1)
        tol = 0.05 if wide else 0.03
        rally = H[1] / max(L1[1], L2[1]) - 1
        if diff > tol or rally < (0.20 if wide else 0.06): continue
        if L2[0] < n - 45 or c[-1] < L2[1] * 0.98: continue
        conf = c[-1] > H[1]
        if conf and c[-1] > H[1] * 1.10: continue
        prox = 1.0 if conf else clamp(1 - (H[1] / c[-1] - 1) / 0.15)
        m = 28 + 20 * (1 - diff / tol) + 15 * clamp(rally / (0.3 if wide else 0.2)) + 13 * prox
        cand = (m, "Confirmed" if conf else "Forming", [(L1[0], L1[1]), (H[0], H[1]), (L2[0], L2[1]), (n - 1, c[-1])])
        if best is None or cand[0] > best[0]: best = cand
    return best


def triple_bottom(c, pts):
    n = len(c); best = None
    for L1, H1, L2, H2, L3 in seq(pts, "LHLHL"):
        lows = [L1[1], L2[1], L3[1]]
        spread = max(lows) / min(lows) - 1
        r1 = H1[1] / max(L1[1], L2[1]) - 1; r2 = H2[1] / max(L2[1], L3[1]) - 1
        if spread > 0.035 or r1 < 0.08 or r2 < 0.08: continue
        if L3[0] < n - 45 or c[-1] < L3[1] * 0.98: continue
        neck = min(H1[1], H2[1]); conf = c[-1] > neck
        if conf and c[-1] > neck * 1.10: continue
        prox = 1.0 if conf else clamp(1 - (neck / c[-1] - 1) / 0.15)
        m = 28 + 20 * (1 - spread / 0.035) + 15 * clamp(min(r1, r2) / 0.15) + 13 * prox
        cand = (m, "Confirmed" if conf else "Forming", [(p[0], p[1]) for p in (L1, H1, L2, H2, L3)] + [(n - 1, c[-1])])
        if best is None or cand[0] > best[0]: best = cand
    return best


def head_shoulders(c, pts):
    """Inverse head & shoulders (three lows, the middle one lowest)."""
    n = len(c); best = None
    for A, H1, B, H2, C in seq(pts, "LHLHL"):
        if not (B[1] < min(A[1], C[1]) * 0.97): continue
        sh = abs(C[1] / A[1] - 1)
        if sh > 0.12 or C[0] < n - 40 or c[-1] < C[1] * 0.99: continue
        if (B[0] - A[0]) < 5 or (C[0] - B[0]) < 5: continue
        neck = (H1[1] + H2[1]) / 2; conf = c[-1] > max(H1[1], H2[1])
        if c[-1] > neck * 1.12: continue
        head = (min(A[1], C[1]) / B[1] - 1)
        prox = 1.0 if conf else clamp(1 - (neck / c[-1] - 1) / 0.15)
        m = 28 + 18 * (1 - sh / 0.12) + 15 * clamp(head / 0.12) + 13 * prox
        cand = (m, "Confirmed" if conf else "Forming", [(p[0], p[1]) for p in (A, H1, B, H2, C)] + [(n - 1, c[-1])])
        if best is None or cand[0] > best[0]: best = cand
    return best


def flip(c):
    """Mirror a price series so a bullish finder can look for the bearish shape."""
    return (1.0 / np.asarray(c)).tolist()


def bull_flag(c):
    n = len(c); t = int(np.argmax(c[-30:])) + n - 30; f = n - 1 - t
    if f < 4 or f > 20 or t < 41: return None
    low = min(c[t - 40:t]); run = c[t] / low - 1
    if run < 0.25: return None
    seg = c[t:]; rng = (max(seg) - min(seg)) / c[t]
    if rng > 0.12 or c[-1] < c[t] * 0.93: return None
    m = 52 + 20 * clamp((run - 0.25) / 0.4) + 18 * (1 - rng / 0.12) + 8 * clamp((c[-1] / c[t] - 0.93) / 0.07)
    lowi = t - 40 + int(np.argmin(c[t - 40:t]))
    return (m, "Forming", [(lowi, c[lowi]), (t, c[t]), (n - 1, c[-1])])


def resistance_breakout(c, pts):
    n = len(c); highs = [p for p in pts if p[2] == "H" and p[0] < n - 1]
    best = None
    for p in highs:
        grp = [q for q in highs if abs(q[1] / p[1] - 1) <= 0.015]
        if len(grp) < 3: continue
        lvl = float(np.mean([q[1] for q in grp])); last = max(q[0] for q in grp)
        if c[-1] < lvl * 0.95 or c[-1] > lvl * 1.05: continue
        if c[-1] > lvl and min(c[-4:]) > lvl * 1.01 and last < n - 30 and c[-5] > lvl: continue   # crossed long ago
        st = "Confirmed" if c[-1] > lvl else "Forming"
        m = 28 + 6 * min(len(grp), 5) + 14 * clamp(1 - abs(c[-1] / lvl - 1) / 0.05)
        cand = (m, st, [(q[0], q[1]) for q in sorted(grp)] + [(n - 1, c[-1])], lvl)
        if best is None or cand[0] > best[0]: best = cand
    return best


def candle_pattern(o, h, l, c, bull=True):
    n = len(c)
    if n < 25: return None
    lo20 = min(l[-21:-1]) if bull else None; hi20 = max(h[-21:-1]) if not bull else None
    if bull:
        near = min(l[-3:]) <= lo20 * 1.01
        eng = c[-2] < o[-2] and c[-1] > o[-1] and c[-1] >= o[-2] and o[-1] <= c[-2]
        star = c[-3] < o[-3] and abs(c[-2] - o[-2]) <= 0.35 * (h[-2] - l[-2] + 1e-9) and max(o[-2], c[-2]) < c[-3] and c[-1] > o[-1] and c[-1] > (o[-3] + c[-3]) / 2
    else:
        near = max(h[-3:]) >= hi20 * 0.99
        eng = c[-2] > o[-2] and c[-1] < o[-1] and c[-1] <= o[-2] and o[-1] >= c[-2]
        star = c[-3] > o[-3] and abs(c[-2] - o[-2]) <= 0.35 * (h[-2] - l[-2] + 1e-9) and min(o[-2], c[-2]) > c[-3] and c[-1] < o[-1] and c[-1] < (o[-3] + c[-3]) / 2
    if not near or not (eng or star): return None
    return (52 if eng else 50, "Confirmed", [(n - 3, c[-3]), (n - 2, c[-2]), (n - 1, c[-1])])


PATTERNS = {
    "ihs": ("Inverse Head & Shoulders", 1), "db": ("Double Bottom", 1), "tb": ("Triple Bottom", 1), "bigw": ("Big W", 1),
    "vcp": ("VCP", 1), "cwh": ("Cup with Handle", 1), "flag": ("Bull Flag", 1), "res": ("Resistance Breakout", 1),
    "ipo": ("IPO Base", 1), "bcl": ("Bullish Candle at a Low", 1),
    "hs": ("Head & Shoulders", 0), "dt": ("Double Top", 0), "tt": ("Triple Top", 0), "bigm": ("Big M", 0), "bcn": ("Bearish Candle at a High", 0),
}


def main():
    S = json.load(open(f"{OUT}/summary.json"))
    try: ipos = {r["symbol"]: r for r in json.load(open(f"{OUT}/ipos.json")) if r.get("base")}
    except Exception: ipos = {}
    res = {k: [] for k in PATTERNS}; info = {}
    for s in S:
        sym = s["symbol"]
        if (s.get("turnover") or 0) < 5: continue
        try: j = json.load(open(f"{OUT}/candles/{sym}.json"))
        except Exception: continue
        c = [float(x) for x in j["c"][-N:]]
        if len(c) < 100: continue
        o = [float(x) for x in j["o"][-N:]]; h = [float(x) for x in j["h"][-N:]]; l = [float(x) for x in j["l"][-N:]]
        n = len(c); off = N - n
        found = {}
        pts = zigzag(c); fp = zigzag(flip(c))
        found["db"] = double_bottom(c, pts); found["bigw"] = double_bottom(c, pts, True)
        found["tb"] = triple_bottom(c, pts); found["ihs"] = head_shoulders(c, pts)
        found["flag"] = bull_flag(c)
        rb = resistance_breakout(c, pts); found["res"] = rb[:3] if rb else None
        found["bcl"] = candle_pattern(o, h, l, c, True)
        # bearish = the bullish shapes on the mirrored series
        fc = flip(c)
        d = double_bottom(fc, fp); found["dt"] = d
        d = double_bottom(fc, fp, True); found["bigm"] = d
        d = triple_bottom(fc, fp); found["tt"] = d
        d = head_shoulders(fc, fp); found["hs"] = d
        found["bcn"] = candle_pattern(o, h, l, c, False)
        if s.get("vcp") == 1 and s.get("pbs"):
            p = s["pbs"]; found["vcp"] = (60 + min(15, max(0, p[0] - p[2])) + (s.get("rs") or 0) / 10, "Forming", [(n - 1, c[-1])])
        if s.get("cup") == 1 and s.get("cpv"):
            pv = float(s["cpv"]); px = c[-1]; dist = (pv / px - 1) * 100
            if -6 <= dist <= 8:
                found["cwh"] = (62 - abs(dist) * 2.5 + (s.get("rs") or 0) / 12, "Confirmed" if px > pv else "Forming", [(n - 1, px)])
        if sym in ipos:
            found["ipo"] = (51, "Forming", [(0, c[0]), (n - 1, c[-1])])
        hit = False
        for pid, v in found.items():
            if not v: continue
            m = int(round(min(98, v[0])))
            if m < 50: continue
            pp = [[int(i) + off, round(float(p), 2)] for i, p in v[2]]
            if pid in ("dt", "bigm", "tt", "hs"):                                   # points were found on the mirrored series
                pp = [[i, round(float(c[i - off]), 2)] for i, _ in pp]
            res[pid].append([sym, m, v[1], pp]); hit = True
        if hit:
            info[sym] = [s.get("name") or sym, s.get("rs"), s.get("ret1"), s.get("sector") or "", [round(x, 2) for x in c]]
    MAXN = {"ihs": 60, "db": 60, "tb": 12, "bigw": 15, "vcp": 30, "cwh": 25, "flag": 25, "res": 30, "ipo": 10, "bcl": 20,
            "hs": 20, "dt": 40, "tt": 10, "bigm": 20, "bcn": 20}
    for k in res: res[k].sort(key=lambda r: -r[1]); res[k] = res[k][:MAXN[k]]
    keep = {r[0] for v in res.values() for r in v}; info = {k: v for k, v in info.items() if k in keep}
    out = {"asOf": json.load(open(f"{OUT}/meta.json")).get("asOf") if os.path.exists(f"{OUT}/meta.json") else None,
           "n": N, "names": {k: v[0] for k, v in PATTERNS.items()}, "patterns": res, "info": info}
    json.dump(out, open(f"{OUT}/patterns.json", "w"), separators=(",", ":"))
    print("patterns:", {k: len(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
