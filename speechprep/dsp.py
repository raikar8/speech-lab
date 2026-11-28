"""Reference algorithms used by the figures and labs (the exercises ask you to write your own versions).

Grouped by week: VAD (4–5), alignment and decoding (6–9), speaker scoring (10), enhancement (11–13),
arrays and echo (12), generation (15–16).
"""
from __future__ import annotations

import numpy as np

from . import signals as S


# ============================================================== VAD (weeks 6–7)
def frame_energy_db(x: np.ndarray, frame: int = 400, hop: int = 160) -> np.ndarray:
    F = S.frame_signal(x, frame, hop)
    return 10 * np.log10(np.mean(F ** 2, axis=1) + 1e-12)


def zero_crossing_rate(x: np.ndarray, frame: int = 400, hop: int = 160) -> np.ndarray:
    F = S.frame_signal(x, frame, hop)
    return np.mean(np.abs(np.diff(np.sign(F), axis=1)) > 0, axis=1)


def energy_vad(x: np.ndarray, thresh_db: float | None = None, frame: int = 400, hop: int = 160,
               margin_db: float = 6.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Frame energy above a threshold. If no threshold, use an adaptive one: noise floor (10th percentile) + margin."""
    e = frame_energy_db(x, frame, hop)
    t = np.percentile(e, 10) + margin_db if thresh_db is None else thresh_db
    return e > t, e, t


def hangover(decisions: np.ndarray, frames: int) -> np.ndarray:
    """Keep the decision 'speech' for `frames` extra frames after speech ends (protects weak word endings)."""
    out = decisions.copy()
    count = 0
    for i, d in enumerate(decisions):
        if d:
            count = frames
        elif count > 0:
            out[i] = True
            count -= 1
    return out


def sohn_llr(x: np.ndarray, n_fft: int = 512, hop: int = 160, noise_frames: int = 10, alpha: float = 0.98,
             noise_update: float = 0.98) -> np.ndarray:
    """Sohn, Kim & Sung (1999) statistical-model VAD: per-frame mean log-likelihood ratio of 'speech + noise'
    vs 'noise only' under complex-Gaussian models, with decision-directed a-priori SNR and noise PSD tracking in
    frames judged as noise."""
    X = S.stft(x, n_fft, hop, center=False)
    P = np.abs(X) ** 2
    lam_n = P[:noise_frames].mean(0) + 1e-12
    xi_prev = np.ones(P.shape[1])
    g_prev = np.ones(P.shape[1])
    llr = np.zeros(len(P))
    for m, p in enumerate(P):
        gamma = np.minimum(p / lam_n, 1e4)                                   # a-posteriori SNR
        xi = alpha * g_prev ** 2 * xi_prev + (1 - alpha) * np.maximum(gamma - 1, 0)  # decision-directed
        xi = np.maximum(xi, 1e-3)
        lk = gamma * xi / (1 + xi) - np.log1p(xi)
        llr[m] = lk.mean()
        g_prev = xi / (1 + xi)
        xi_prev = gamma
        if llr[m] < 0.15:                                                    # update noise only in noise frames
            lam_n = noise_update * lam_n + (1 - noise_update) * p
    return llr


def frame_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    n = min(len(pred), len(truth))
    p, t = pred[:n].astype(bool), truth[:n].astype(bool)
    tp, fp = np.sum(p & t), np.sum(p & ~t)
    fn, tn = np.sum(~p & t), np.sum(~p & ~t)
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "false_alarm": fp / max(1, fp + tn), "miss": fn / max(1, fn + tp),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "accuracy": (tp + tn) / max(1, n)}


def roc(scores: np.ndarray, truth: np.ndarray, n: int = 60):
    n_ = min(len(scores), len(truth))
    s, t = scores[:n_], truth[:n_].astype(bool)
    ths = np.quantile(s, np.linspace(0, 1, n))
    fa = [np.mean(s[~t] > th) for th in ths]
    hit = [np.mean(s[t] > th) for th in ths]
    return np.array(fa), np.array(hit), ths


def hysteresis_segments(prob: np.ndarray, on: float = 0.5, off: float = 0.35, min_speech: int = 25,
                        min_silence: int = 10, pad: int = 3) -> list[tuple[int, int]]:
    """Silero-style segmentation of a per-frame speech probability: start when prob ≥ on, end once prob has stayed
    below off for min_silence frames; drop segments shorter than min_speech frames; pad both ends."""
    segs, start, below = [], None, 0
    for i, p in enumerate(prob):
        if start is None:
            if p >= on:
                start, below = i, 0
        else:
            below = below + 1 if p < off else 0
            if below >= min_silence:
                end = i - below + 1
                if end - start >= min_speech:
                    segs.append((max(0, start - pad), min(len(prob), end + pad)))
                start, below = None, 0
    if start is not None and len(prob) - start >= min_speech:
        segs.append((max(0, start - pad), len(prob)))
    return segs


# ============================================================== alignment & decoding (weeks 8–11)
def dtw(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, list[tuple[int, int]]]:
    """Dynamic time warping between feature sequences a (n×d) and b (m×d) with Euclidean local cost and
    steps (1,0), (0,1), (1,1). Returns total cost, the accumulated-cost matrix and the optimal path."""
    n, m = len(a), len(b)
    C = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
    return float(D[n, m]), D[1:, 1:], path[::-1]


def viterbi(log_init: np.ndarray, log_trans: np.ndarray, log_emit: np.ndarray):
    """Most likely HMM state sequence. log_emit is (T, S). Returns (path, best log-prob, delta table)."""
    T, Sn = log_emit.shape
    delta = np.full((T, Sn), -np.inf)
    psi = np.zeros((T, Sn), int)
    delta[0] = log_init + log_emit[0]
    for t in range(1, T):
        cand = delta[t - 1][:, None] + log_trans
        psi[t] = np.argmax(cand, 0)
        delta[t] = cand[psi[t], np.arange(Sn)] + log_emit[t]
    path = [int(np.argmax(delta[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    return path[::-1], float(delta[-1].max()), delta


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int, list[tuple[str, str, str]]]:
    """Levenshtein alignment: returns (substitutions, deletions, insertions, aligned [(op, ref, hyp)])."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ali = n, m, []
    s = d = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            op = "=" if ref[i - 1] == hyp[j - 1] else "S"
            s += op == "S"
            ali.append((op, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            d += 1
            ali.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ins += 1
            ali.append(("I", "", hyp[j - 1]))
            j -= 1
    return s, d, ins, ali[::-1]


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    s, d, i, _ = edit_ops(r, hyp.split())
    return (s + d + i) / max(1, len(r))


def logsumexp(a, axis=None):
    a = np.asarray(a, float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis) if axis is not None else float(out.squeeze())


def ctc_forward(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> tuple[float, np.ndarray]:
    """CTC forward algorithm in log space. log_probs (T, V); returns (log p(labels|x), alpha (T, 2U+1))."""
    ext = [blank]
    for l in labels:
        ext += [l, blank]
    T, L = len(log_probs), len(ext)
    alpha = np.full((T, L), -np.inf)
    alpha[0, 0] = log_probs[0, blank]
    if L > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(L):
            terms = [alpha[t - 1, s]]
            if s > 0:
                terms.append(alpha[t - 1, s - 1])
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])
            alpha[t, s] = logsumexp(terms) + log_probs[t, ext[s]]
    ll = logsumexp([alpha[-1, -1], alpha[-1, -2]]) if L > 1 else alpha[-1, -1]
    return float(ll), alpha


def ctc_greedy(log_probs: np.ndarray, blank: int = 0) -> list[int]:
    best = np.argmax(log_probs, 1)
    out, prev = [], None
    for b in best:
        if b != prev and b != blank:
            out.append(int(b))
        prev = b
    return out


def ctc_prefix_beam(log_probs: np.ndarray, beam: int = 8, blank: int = 0, lm=None, lm_weight: float = 0.0,
                    bonus: float = 0.0) -> list[tuple[tuple[int, ...], float]]:
    """CTC prefix beam search. lm(prefix, token) -> log-prob for shallow fusion; bonus = per-token insertion bonus.
    Returns the final beam as [(prefix, score)] best first."""
    beams = {(): (0.0, -np.inf)}  # prefix -> (log p ending in blank, log p ending in non-blank)
    for t in range(len(log_probs)):
        nxt: dict = {}

        def add(pfx, pb, pnb):
            ob, onb = nxt.get(pfx, (-np.inf, -np.inf))
            nxt[pfx] = (np.logaddexp(ob, pb), np.logaddexp(onb, pnb))
        for pfx, (pb, pnb) in beams.items():
            tot = np.logaddexp(pb, pnb)
            add(pfx, tot + log_probs[t, blank], -np.inf)
            for c in range(log_probs.shape[1]):
                if c == blank:
                    continue
                p = log_probs[t, c]
                extra = (lm_weight * lm(pfx, c) if lm else 0.0) + bonus
                if pfx and pfx[-1] == c:
                    add(pfx, -np.inf, pnb + p)              # repeat collapses
                    add(pfx + (c,), -np.inf, pb + p + extra)  # needs a blank in between
                else:
                    add(pfx + (c,), -np.inf, tot + p + extra)
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    return [(p, float(np.logaddexp(*v))) for p, v in sorted(beams.items(), key=lambda kv: -np.logaddexp(*kv[1]))]


# ============================================================== speaker scoring (week 12)
def cosine_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.sum(a * b, -1)


def eer(target: np.ndarray, nontarget: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold."""
    ths = np.sort(np.r_[target, nontarget])
    frr = np.array([np.mean(target < t) for t in ths])
    far = np.array([np.mean(nontarget >= t) for t in ths])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(ths[i])


# ============================================================== enhancement (weeks 13, 15)
def noise_psd_init(P: np.ndarray, frames: int = 10) -> np.ndarray:
    return P[:frames].mean(0) + 1e-12


def spectral_subtraction(Y: np.ndarray, lam_n: np.ndarray, over: float = 1.0, floor: float = 0.02,
                         power: bool = True) -> np.ndarray:
    """Boll (1979)-style subtraction with over-subtraction factor and spectral floor. Returns the gain."""
    P = np.abs(Y) ** 2
    if power:
        G2 = np.maximum(1 - over * lam_n / (P + 1e-12), floor ** 2)
        return np.sqrt(G2)
    G = np.maximum(1 - over * np.sqrt(lam_n) / (np.abs(Y) + 1e-12), floor)
    return G


def dd_snr(Y: np.ndarray, lam_n: np.ndarray, alpha: float = 0.98, xi_min_db: float = -25):
    """Decision-directed a-priori SNR (Ephraim & Malah 1984). Returns (xi, gamma) per frame/bin."""
    P = np.abs(Y) ** 2
    gamma = P / lam_n
    xi = np.zeros_like(gamma)
    A2_prev = np.zeros(Y.shape[1])
    xmin = 10 ** (xi_min_db / 10)
    for m in range(len(Y)):
        xi[m] = np.maximum(alpha * A2_prev / lam_n + (1 - alpha) * np.maximum(gamma[m] - 1, 0), xmin)
        G = xi[m] / (1 + xi[m])
        A2_prev = (G ** 2) * P[m]
    return xi, gamma


def wiener_gain(xi: np.ndarray, g_min: float = 0.05) -> np.ndarray:
    return np.maximum(xi / (1 + xi), g_min)


def mmse_stsa_gain(xi: np.ndarray, gamma: np.ndarray, g_min: float = 0.05) -> np.ndarray:
    """Ephraim–Malah MMSE short-time spectral amplitude gain."""
    from scipy.special import i0e, i1e
    v = xi / (1 + xi) * gamma
    vc = np.minimum(v, 500)                                   # the exact formula is only evaluated where it is stable
    g = (np.sqrt(np.pi) / 2) * (np.sqrt(vc) / np.maximum(gamma, 1e-12)) * ((1 + vc) * i0e(vc / 2) + vc * i1e(vc / 2))
    g = np.where(v > 500, xi / (1 + xi), g)                   # large v: the MMSE-STSA gain tends to the Wiener gain
    return np.clip(np.nan_to_num(g, nan=1.0), g_min, 1.0)


def enhance(y: np.ndarray, method: str = "wiener", n_fft: int = 512, hop: int = 128, noise_frames: int = 15,
            **kw) -> np.ndarray:
    Y = S.stft(y, n_fft, hop)
    lam = noise_psd_init(np.abs(Y) ** 2, noise_frames)
    if method == "subtraction":
        G = spectral_subtraction(Y, lam, kw.get("over", 2.0), kw.get("floor", 0.02))
    else:
        xi, gamma = dd_snr(Y, lam, kw.get("alpha", 0.98))
        G = wiener_gain(xi, kw.get("g_min", 0.05)) if method == "wiener" else mmse_stsa_gain(xi, gamma, kw.get("g_min", 0.05))
    return S.istft(G * Y, n_fft, hop, length=len(y))


def oracle_masks(S_: np.ndarray, N_: np.ndarray) -> dict:
    """Ideal masks from clean speech STFT S_ and noise STFT N_ (Y = S_ + N_)."""
    Y = S_ + N_
    ps, pn = np.abs(S_) ** 2, np.abs(N_) ** 2
    ibm = (ps > pn).astype(float)
    irm = np.sqrt(ps / (ps + pn + 1e-12))
    psm = np.clip(np.abs(S_) / (np.abs(Y) + 1e-12) * np.cos(np.angle(S_) - np.angle(Y)), 0, 1)
    crm = S_ / (Y + 1e-12)
    return {"IBM": ibm, "IRM": irm, "PSM": psm, "cIRM": crm}


# ============================================================== arrays & echo (week 14)
def steering_vector(freq: float, angles_deg: np.ndarray, n_mics: int, spacing: float, c: float = 343.0):
    """Far-field steering vectors of a uniform linear array; returns (n_angles, n_mics)."""
    pos = np.arange(n_mics) * spacing
    tau = pos[None] * np.cos(np.deg2rad(angles_deg))[:, None] / c
    return np.exp(-2j * np.pi * freq * tau)


def beam_pattern(weights: np.ndarray, freq: float, n_mics: int, spacing: float, angles=np.linspace(0, 180, 361)):
    A = steering_vector(freq, angles, n_mics, spacing)
    return angles, np.abs(A @ weights.conj())


def das_weights(freq: float, look_deg: float, n_mics: int, spacing: float):
    return steering_vector(freq, np.array([look_deg]), n_mics, spacing)[0] / n_mics


def mvdr_weights(R: np.ndarray, d: np.ndarray) -> np.ndarray:
    Ri = np.linalg.pinv(R)
    return Ri @ d / (d.conj() @ Ri @ d)


def nlms_aec(far: np.ndarray, mic: np.ndarray, taps: int = 256, mu: float = 0.5, eps: float = 1e-6,
             freeze: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Time-domain NLMS echo canceller. Returns (error signal = echo-cancelled mic, final filter)."""
    w = np.zeros(taps)
    buf = np.zeros(taps)
    e = np.zeros(len(mic))
    for n in range(len(mic)):
        buf = np.roll(buf, 1)
        buf[0] = far[n]
        yhat = w @ buf
        e[n] = mic[n] - yhat
        if freeze is None or not freeze[n]:
            w += mu * e[n] * buf / (buf @ buf + eps)
    return e, w


# ============================================================== generation (weeks 20–21)
def griffin_lim(mag: np.ndarray, n_iter: int = 32, n_fft: int = 512, hop: int = 128, length: int | None = None,
                seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phase = np.exp(2j * np.pi * rng.random(mag.shape))
    x = S.istft(mag * phase, n_fft, hop, length=length)
    for _ in range(n_iter):
        X = S.stft(x, n_fft, hop)
        X = X[:len(mag)] if len(X) >= len(mag) else np.pad(X, ((0, len(mag) - len(X)), (0, 0)))
        x = S.istft(mag * np.exp(1j * np.angle(X)), n_fft, hop, length=length)
    return x


def kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=len(X) < k)].copy()
    for _ in range(iters):
        a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if np.any(a == j):
                C[j] = X[a == j].mean(0)
    return C


def rvq_train(X: np.ndarray, n_q: int, k: int, seed: int = 0) -> list[np.ndarray]:
    books, R = [], X.copy()
    for q in range(n_q):
        C = kmeans(R, k, seed=seed + q)
        idx = np.argmin(((R[:, None] - C[None]) ** 2).sum(-1), 1)
        R = R - C[idx]
        books.append(C)
    return books


def rvq_encode_decode(X: np.ndarray, books: list[np.ndarray], n_use: int | None = None):
    R, out, codes = X.copy(), np.zeros_like(X), []
    for C in books[:n_use]:
        idx = np.argmin(((R[:, None] - C[None]) ** 2).sum(-1), 1)
        out += C[idx]
        R = R - C[idx]
        codes.append(idx)
    return out, codes
