#!/usr/bin/env python3
"""Pure-CPU offline algorithmic ablation probe for Org-OPD (fast PyTorch CPU).

Zero GPU usage. Strict leak-free disjoint splits:
  - Queries:      105 stratified problems from rows [0, 2000)
  - Background:   rows [2000, 3500)
  - Anchors:      rows [4000, 4512) for K=512, [4000, 6048) for K=2048, [4000, 8096) for K=4096
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(min(16, os.cpu_count() or 8))

ROOT = Path("/data/home/zdhs0051/zdhs0051_data/Project_for_LLM/Org-OPD-main")
BANK_PATH = ROOT / "datasets/org_opd/Qwen3-4B-nothink/mean_probs.npy"
REC_DIR = ROOT / "datasets/org_opd/Qwen3-4B-nothink/records"
META_PATH = ROOT / "datasets/org_opd/deepmath_10k_seed42.jsonl"
OUT_JSON = ROOT / "diagnostics/org_probe/cpu_ablation_results.json"

t0 = time.time()
print("=== [1] Loading metadata & strict leak-free split ===", flush=True)
meta = []
with open(META_PATH) as f:
    for idx, line in enumerate(f):
        obj = json.loads(line)
        parts = [p.strip() for p in obj.get("topic", "").split("->")]
        l2 = parts[1] if len(parts) > 1 else parts[0]
        l3 = " -> ".join(parts[1:3]) if len(parts) > 2 else l2
        meta.append((idx, obj["id"], l2, l3))

V = 151936
rng = np.random.default_rng(42)

anchor_rows_512 = np.arange(4000, 4512)
anchor_l2 = np.array([meta[i][2] for i in anchor_rows_512])
anchor_l3 = np.array([meta[i][3] for i in anchor_rows_512])

target_l2s = [
    "Algebra",
    "Calculus",
    "Precalculus",
    "Geometry",
    "Applied Mathematics",
    "Number Theory",
    "Discrete Mathematics",
]
query_indices = []
for t in target_l2s:
    cands = [i for i in range(2000) if meta[i][2] == t]
    chosen = rng.choice(cands, size=min(15, len(cands)), replace=False)
    query_indices.extend(chosen.tolist())
query_indices = sorted(query_indices)
query_l2 = np.array([meta[i][2] for i in query_indices])
query_l3 = np.array([meta[i][3] for i in query_indices])

mp = np.load(BANK_PATH, mmap_mode="r")
a_bar = np.array(mp[2000:3500], dtype=np.float32).mean(axis=0)
a_bar = np.maximum(a_bar, 1e-12)
a_bar /= a_bar.sum()
A_raw = np.array(mp[4000:4512], dtype=np.float32, copy=True)
print(f"Loaded A_raw {A_raw.shape} & disjoint bg a_bar in {time.time()-t0:.1f}s", flush=True)

perm_rng = np.random.default_rng(20261203)
vocab_perm = perm_rng.permutation(V)
inv_perm = np.argsort(vocab_perm)

print("=== [2] Loading 105 held-out records ===", flush=True)
tok_ids_list, tok_p_list, tok_other_list, tok_h_list, tok_qidx_list = [], [], [], [], []
seq_all_list, seq_he_list, seq_h1_list, seq_h2_list = [], [], [], []
chunk32_he_list, chunk32_qidx = [], []
grad_chunks = []


def sparse_to_mean(sub_ids, sub_p, sub_other):
    acc = np.zeros(V, dtype=np.float32)
    np.add.at(acc, sub_ids.ravel(), sub_p.ravel())
    rem_mass = float(sub_other.sum())
    n_tok = max(len(sub_other), 1)
    acc /= n_tok
    if rem_mass > 0:
        acc += (rem_mass / n_tok) * a_bar
    acc /= max(acc.sum(), 1e-12)
    return acc


for qi, row_idx in enumerate(query_indices):
    rid = meta[row_idx][1]
    rec = np.load(REC_DIR / f"{rid}.npz")
    lp = rec["token_topk_logprobs"].astype(np.float32)
    ids = rec["token_topk_ids"].astype(np.int64)
    other = np.clip(rec["token_other_probs"].astype(np.float32), 0.0, 1.0)
    p = np.exp(lp)
    s = p.sum(axis=-1, keepdims=True) + other[:, None]
    p = p / np.maximum(s, 1e-12)
    other = other / np.maximum(s[:, 0], 1e-12)
    h = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=-1)
    L = len(h)

    seq_all_list.append(rec["mean_probs"].astype(np.float32))
    mid = L // 2
    seq_h1_list.append(sparse_to_mean(ids[:mid], p[:mid], other[:mid]))
    seq_h2_list.append(sparse_to_mean(ids[mid:], p[mid:], other[mid:]))

    he_pos = np.where(h >= 0.5)[0]
    if len(he_pos) >= 8:
        seq_he_list.append(sparse_to_mean(ids[he_pos], p[he_pos], other[he_pos]))
    else:
        seq_he_list.append(rec["mean_probs"].astype(np.float32))

    if len(he_pos) > 0:
        pick = rng.choice(he_pos, size=min(16, len(he_pos)), replace=False)
        for pos in pick:
            tok_ids_list.append(ids[pos])
            tok_p_list.append(p[pos])
            tok_other_list.append(other[pos])
            tok_h_list.append(h[pos])
            tok_qidx_list.append(qi)

    if len(he_pos) >= 32:
        n_ch = min(4, len(he_pos) // 32)
        for c in range(n_ch):
            sl = he_pos[c * 32 : (c + 1) * 32]
            chunk32_he_list.append(sparse_to_mean(ids[sl], p[sl], other[sl]))
            chunk32_qidx.append(qi)
            if len(grad_chunks) < 12 and c == 0:
                grad_chunks.append((ids[sl], p[sl], other[sl], qi))

tok_ids = np.stack(tok_ids_list)
tok_p = np.stack(tok_p_list)
tok_other = np.array(tok_other_list, dtype=np.float32)
tok_h = np.array(tok_h_list, dtype=np.float32)
tok_qidx = np.array(tok_qidx_list, dtype=np.int64)
tok_l2 = query_l2[tok_qidx]
tok_l3 = query_l3[tok_qidx]
tok_top1 = tok_ids[:, 0]

tok_ids_null = vocab_perm[tok_ids]
a_bar_null = a_bar[inv_perm]

seq_all = np.stack(seq_all_list)
seq_he = np.stack(seq_he_list)
seq_he_null = np.ascontiguousarray(seq_he[:, inv_perm])
seq_h1 = np.stack(seq_h1_list)
seq_h2 = np.stack(seq_h2_list)
seq_h1_null = np.ascontiguousarray(seq_h1[:, inv_perm])
seq_h2_null = np.ascontiguousarray(seq_h2[:, inv_perm])
chunk32_he = np.stack(chunk32_he_list)
chunk32_he_null = np.ascontiguousarray(chunk32_he[:, inv_perm])
chunk32_qidx = np.array(chunk32_qidx)

print(
    f"Loaded: Nt={len(tok_h)} H>=0.5 tokens, Nc32={len(chunk32_he)}, Nq={len(seq_all)} in {time.time()-t0:.1f}s",
    flush=True,
)


def mm(A_np, B_np):
    return torch.mm(torch.from_numpy(A_np), torch.from_numpy(B_np)).numpy()


@torch.no_grad()
def build_anchor_transforms(A_np, bg_np):
    # Multi-threaded PyTorch CPU ops (~3s total instead of 130s in single-thread numpy)
    A = torch.from_numpy(A_np)
    bg = torch.from_numpy(bg_np)
    log_bg = torch.log(bg.clamp_min(1e-12))

    transforms = {}
    # 0. Raw Log (exact current org_opd.py)
    a0 = A.clamp_min(1e-12)
    a0 = a0 / a0.sum(dim=-1, keepdim=True)
    log_a0 = a0.log()
    transforms["M0_RawLog_1e-12"] = ("linear", log_a0.numpy())

    # 1. Smoothed PMI (note: mathematically identical to SmoothLog inside softmax_k!)
    for alpha, tag in [(0.005, "M1_SmoothPMI_a0.005"), (0.02, "M2_SmoothPMI_a0.02"), (0.05, "M3_SmoothPMI_a0.05")]:
        am = (1.0 - alpha) * A + alpha * bg.unsqueeze(0)
        am = am / am.sum(dim=-1, keepdim=True)
        pmi = am.log() - log_bg.unsqueeze(0)
        transforms[tag] = ("linear", pmi.numpy())

    # 2. Boilerplate-Damped Smooth PMI: w(v) = 1 / (1 + bg(v) / c) * PMI_k(v)
    # Unlike pure column-shift, multiplicative column damping DOES NOT cancel in softmax_k!
    am02 = 0.98 * A + 0.02 * bg.unsqueeze(0)
    am02 = am02 / am02.sum(dim=-1, keepdim=True)
    pmi02 = am02.log() - log_bg.unsqueeze(0)
    for c, tag in [(1e-3, "M4_DampPMI_c1e-3"), (2e-4, "M5_DampPMI_c2e-4")]:
        w = 1.0 / (1.0 + bg / c)  # downweights high-freq stopwords (top-50 have bg > 2e-3)
        transforms[tag] = ("linear", (pmi02 * w.unsqueeze(0)).numpy())

    # 3. IDF-Weighted Smooth PMI: w(v) = clamp(-log10(bg) - 2, min=0) * PMI_k(v)
    w_idf = (-torch.log10(bg.clamp_min(1e-12)) - 2.0).clamp_min(0.0)
    transforms["M6_IDF_PMI_a0.02"] = ("linear", (pmi02 * w_idf.unsqueeze(0)).numpy())

    # 4. Row-L2-normalized Damped PMI (prevents verbose/unusual anchors from hijacking softmax)
    m_dp = pmi02 * (1.0 / (1.0 + bg / 1e-3)).unsqueeze(0)
    m_dp_n = m_dp / (m_dp.norm(dim=-1, keepdim=True) + 1e-8)
    transforms["M7_DampPMI_RowL2"] = ("linear", m_dp_n.numpy())

    # 5. Bounded Log-Lift Cosine
    ll = torch.log1p(A / (bg.unsqueeze(0) + 1e-5))
    ll_c = ll - ll.mean(dim=0, keepdim=True)
    ll_c = ll_c / (ll_c.norm(dim=-1, keepdim=True) + 1e-8)
    transforms["M8_LogLift_Cos"] = ("linear", ll_c.numpy())

    # 6. Centered Sqrt Cosine (Hellinger geometry)
    sqA = A.clamp_min(0.0).sqrt()
    sq_c = sqA - sqA.mean(dim=0, keepdim=True)
    sq_c = sq_c / (sq_c.norm(dim=-1, keepdim=True) + 1e-8)
    transforms["M9_Sqrt_CenterCos"] = ("sqrt", sq_c.numpy())

    return transforms


transforms = build_anchor_transforms(A_raw, a_bar)
print(f"Built {len(transforms)} anchor transforms in {time.time()-t0:.1f}s", flush=True)


def score_sparse_fast(mode, M_T, ids, p, other, bg_vec):
    N = len(p)
    K = M_T.shape[1]
    out = np.empty((N, K), dtype=np.float32)
    w = p if mode == "linear" else np.sqrt(np.maximum(p, 0.0))
    tail = (bg_vec @ M_T) if mode == "linear" else None
    bs = 128
    for st in range(0, N, bs):
        ed = min(st + bs, N)
        gathered = M_T[ids[st:ed]]
        sc = np.einsum("nk,nkd->nd", w[st:ed], gathered, optimize=True)
        if tail is not None:
            sc += other[st:ed, None] * tail[None, :]
        out[st:ed] = sc
    return out


def score_dense_fast(mode, M_T, P):
    X = P if mode == "linear" else np.sqrt(np.maximum(P, 0.0)).astype(np.float32)
    return mm(X, M_T)


def softmax_np(x, tau):
    z = x / tau
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def mean_entropy(q):
    return float(-(q * np.log(np.maximum(q, 1e-30))).sum(axis=-1).mean())


def calibrate_tau(scores, target_h=4.0):
    lo, hi = 1e-5, 1e3
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if mean_entropy(softmax_np(scores, mid)) < target_h:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def spearman_rows(X, Y):
    rx = np.argsort(np.argsort(X, axis=-1), axis=-1).astype(np.float32)
    ry = np.argsort(np.argsort(Y, axis=-1), axis=-1).astype(np.float32)
    rx -= rx.mean(axis=-1, keepdims=True)
    ry -= ry.mean(axis=-1, keepdims=True)
    num = (rx * ry).sum(axis=-1)
    den = np.sqrt((rx * rx).sum(axis=-1) * (ry * ry).sum(axis=-1) + 1e-12)
    return num / den


def topic_metrics(scores, tau, q_l2, q_l3, a_l2, a_l3):
    q = softmax_np(scores, tau)
    h = mean_entropy(q)
    match_l2 = (q_l2[:, None] == a_l2[None, :]).astype(np.float32)
    match_l3 = (q_l3[:, None] == a_l3[None, :]).astype(np.float32)
    w_l2 = float((q * match_l2).sum(axis=-1).mean())
    rand_l2 = float(match_l2.mean())
    rand_l3 = float(match_l3.mean())
    top5 = np.argpartition(-scores, 5, axis=-1)[:, :5]
    top5_l2 = float(np.take_along_axis(match_l2, top5, axis=-1).mean())
    top5_l3 = float(np.take_along_axis(match_l3, top5, axis=-1).mean())
    return dict(
        tau=round(tau, 5),
        H=round(h, 3),
        wL2=round(w_l2, 4),
        liftL2=round(w_l2 / max(rand_l2, 1e-9), 3),
        top5L2=round(top5_l2, 4),
        top5L2_lift=round(top5_l2 / max(rand_l2, 1e-9), 3),
        top5L3=round(top5_l3, 4),
        top5L3_lift=round(top5_l3 / max(rand_l3, 1e-9), 3),
    )


def same_q_coherence(scores, tau, qidx, top1=None):
    q = softmax_np(scores, tau)
    qn = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    S = mm(qn, qn.T)
    N = len(qidx)
    same_vals, diff_vals = [], []
    r_p = np.random.default_rng(123)
    for i in range(N):
        same_js = np.where((qidx == qidx[i]) & (np.arange(N) != i))[0]
        if top1 is not None:
            same_js = same_js[top1[same_js] != top1[i]]
        if len(same_js) > 0:
            same_vals.append(float(S[i, same_js].mean()))
        diff_js = np.where(qidx != qidx[i])[0]
        pick_d = r_p.choice(diff_js, size=min(20, len(diff_js)), replace=False)
        diff_vals.append(float(S[i, pick_d].mean()))
    sm, dm = float(np.mean(same_vals)), float(np.mean(diff_vals))
    return round(sm, 4), round(dm, 4), round(sm - dm, 4)


def half_retrieval(s1, s2, tau):
    q1 = softmax_np(s1, tau)
    q2 = softmax_np(s2, tau)
    q1n = q1 / (np.linalg.norm(q1, axis=-1, keepdims=True) + 1e-12)
    q2n = q2 / (np.linalg.norm(q2, axis=-1, keepdims=True) + 1e-12)
    sim = q1n @ q2n.T
    Nq = len(q1)
    ranks = np.array([int((sim[i] > sim[i, i]).sum()) + 1 for i in range(Nq)])
    return dict(
        R1=round(float((ranks == 1).mean()), 4),
        R5=round(float((ranks <= 5).mean()), 4),
        MRR=round(float((1.0 / ranks).mean()), 4),
    )


results = {
    "part_a_token": {},
    "part_a_chunk32": {},
    "part_a_seq_he": {},
    "part_a_seq_all": {},
    "part_b_grad": {},
    "part_c_chunk_grad": {},
    "part_d_k_scaling": {},
}

print(f"\n=== [3] PART A: SEMANTIC QUALITY [t={time.time()-t0:.1f}s] ===", flush=True)
print(
    f"{'Token (H>=0.5)':24s} | {'tau':>6s} {'H':>5s} | {'top5L2':>6s} {'liftL2':>6s} | {'top5L3':>6s} {'liftL3':>6s} | {'nullL2':>6s} | {'1hotRho':>7s} | {'sameQ-diffQ':>11s}",
    flush=True,
)
tok_taus = {}
M_T_cache = {}
for name, (mode, M) in transforms.items():
    M_T = np.ascontiguousarray(M.T)
    M_T_cache[name] = M_T
    sc = score_sparse_fast(mode, M_T, tok_ids, tok_p, tok_other, a_bar)
    tau = calibrate_tau(sc, target_h=4.0)
    tok_taus[name] = tau
    sc_null = score_sparse_fast(mode, M_T, tok_ids_null, tok_p, tok_other, a_bar_null)
    sc_1h = M_T[tok_top1]
    rho_1h = float(np.median(spearman_rows(sc, sc_1h)))

    pairs = [(name + "@0.5", 0.5), (name, tau)] if name == "M0_RawLog_1e-12" else [(name, tau)]
    for tag, t_use in pairs:
        tm = topic_metrics(sc, t_use, tok_l2, tok_l3, anchor_l2, anchor_l3)
        tm_null = topic_metrics(sc_null, t_use, tok_l2, tok_l3, anchor_l2, anchor_l3)
        sm, dm, margin = same_q_coherence(sc, t_use, tok_qidx, top1=tok_top1)
        tm.update(dict(null_top5L2=tm_null["top5L2"], onehot_med_rho=round(rho_1h, 4), sameQ_margin=margin))
        results["part_a_token"][tag] = tm
        print(
            f"{tag:24s} | {t_use:6.4f} {tm['H']:5.2f} | {tm['top5L2']:6.4f} {tm['top5L2_lift']:5.2f}x | "
            f"{tm['top5L3']:6.4f} {tm['top5L3_lift']:5.2f}x | {tm_null['top5L2']:6.4f} | {rho_1h:7.4f} | {margin:+11.4f}",
            flush=True,
        )

print("\n--- A2. Chunk-32 (H>=0.5) & Sequence-level (SeqHE / SeqALL / Half1->Half2) ---", flush=True)
print(
    f"{'Granularity + Method':30s} | {'tau':>7s} {'H':>5s} | {'top5L2':>6s} {'liftL2':>6s} | {'top5L3':>6s} {'liftL3':>6s} | {'nullL2':>6s} | extra",
    flush=True,
)
chunk_taus = {}
for name in transforms.keys():
    mode, _ = transforms[name]
    M_T = M_T_cache[name]
    sc = score_dense_fast(mode, M_T, chunk32_he)
    tau = calibrate_tau(sc, target_h=4.0)
    chunk_taus[name] = tau
    sc_null = score_dense_fast(mode, M_T, chunk32_he_null)
    tm = topic_metrics(sc, tau, query_l2[chunk32_qidx], query_l3[chunk32_qidx], anchor_l2, anchor_l3)
    tm_n = topic_metrics(sc_null, tau, query_l2[chunk32_qidx], query_l3[chunk32_qidx], anchor_l2, anchor_l3)
    _, _, mg = same_q_coherence(sc, tau, chunk32_qidx)
    tm.update(dict(null_top5L2=tm_n["top5L2"], sameQ_margin=mg))
    results["part_a_chunk32"][name] = tm
    print(
        f"{'Ch32_' + name:30s} | {tau:7.4f} {tm['H']:5.2f} | {tm['top5L2']:6.4f} {tm['top5L2_lift']:5.2f}x | "
        f"{tm['top5L3']:6.4f} {tm['top5L3_lift']:5.2f}x | {tm_n['top5L2']:6.4f} | sameQ-diffQ={mg:+.4f}",
        flush=True,
    )

print("-" * 108, flush=True)
for name in transforms.keys():
    mode, _ = transforms[name]
    M_T = M_T_cache[name]
    sc = score_dense_fast(mode, M_T, seq_he)
    tau = calibrate_tau(sc, target_h=4.0)
    sc_null = score_dense_fast(mode, M_T, seq_he_null)
    tm = topic_metrics(sc, tau, query_l2, query_l3, anchor_l2, anchor_l3)
    tm_n = topic_metrics(sc_null, tau, query_l2, query_l3, anchor_l2, anchor_l3)
    ret = half_retrieval(score_dense_fast(mode, M_T, seq_h1), score_dense_fast(mode, M_T, seq_h2), tau)
    ret_n = half_retrieval(score_dense_fast(mode, M_T, seq_h1_null), score_dense_fast(mode, M_T, seq_h2_null), tau)
    tm.update(dict(null_top5L2=tm_n["top5L2"], half_ret=ret, half_ret_null=ret_n))
    results["part_a_seq_he"][name] = tm
    print(
        f"{'SeqHE_' + name:30s} | {tau:7.4f} {tm['H']:5.2f} | {tm['top5L2']:6.4f} {tm['top5L2_lift']:5.2f}x | "
        f"{tm['top5L3']:6.4f} {tm['top5L3_lift']:5.2f}x | {tm_n['top5L2']:6.4f} | "
        f"R1={ret['R1']:.2f} R5={ret['R5']:.2f} MRR={ret['MRR']:.3f} (null={ret_n['MRR']:.3f})",
        flush=True,
    )

print("-" * 108, flush=True)
for name in ["M0_RawLog_1e-12", "M2_SmoothPMI_a0.02", "M3_SmoothPMI_a0.05", "M4_DampPMI_c1e-3", "M6_IDF_PMI_a0.02"]:
    mode, _ = transforms[name]
    M_T = M_T_cache[name]
    sc = score_dense_fast(mode, M_T, seq_all)
    tau = calibrate_tau(sc, target_h=4.0)
    tm = topic_metrics(sc, tau, query_l2, query_l3, anchor_l2, anchor_l3)
    results["part_a_seq_all"][name] = tm
    print(
        f"{'SeqALL_' + name:30s} | {tau:7.4f} {tm['H']:5.2f} | {tm['top5L2']:6.4f} {tm['top5L2_lift']:5.2f}x | "
        f"{tm['top5L3']:6.4f} {tm['top5L3_lift']:5.2f}x | {'--':>6s} | (full mean_probs)",
        flush=True,
    )

print(f"\n=== [4] PART B: EXACT FULL-VOCAB GRADIENT GEOMETRY (256 real H>=0.5 tokens) [t={time.time()-t0:.1f}s] ===", flush=True)
g_idx = rng.choice(len(tok_h), size=min(256, len(tok_h)), replace=False)
B_g = len(g_idx)

P_T = np.zeros((B_g, V), dtype=np.float32)
for bi, ti in enumerate(g_idx):
    P_T[bi] = tok_other[ti] * a_bar
    P_T[bi, tok_ids[ti]] = tok_p[ti]
P_T = np.maximum(P_T, 1e-12)
P_T /= P_T.sum(axis=-1, keepdims=True)
Z_T = np.log(P_T)

top2k_vocab = np.argsort(-a_bar)[:2000]


def make_student(Z_T_mat, temp, sigma_top, sigma_tail, seed):
    r_s = np.random.default_rng(seed)
    Z_S = Z_T_mat / temp
    for bi, ti in enumerate(g_idx):
        Z_S[bi, tok_ids[ti]] += r_s.normal(0.0, sigma_top, size=64).astype(np.float32)
        Z_S[bi, top2k_vocab] += r_s.normal(0.0, sigma_tail, size=len(top2k_vocab)).astype(np.float32)
    Z_S -= Z_S.max(axis=-1, keepdims=True)
    P_S = np.exp(Z_S)
    P_S /= P_S.sum(axis=-1, keepdims=True)
    return P_S.astype(np.float32)


P_S_A = make_student(Z_T, temp=0.82, sigma_top=0.35, sigma_tail=0.25, seed=101)
P_S_B = make_student(Z_T, temp=1.15, sigma_top=0.30, sigma_tail=0.25, seed=202)
P_T_null = np.ascontiguousarray(P_T[:, inv_perm])
P_S_A_null = np.ascontiguousarray(P_S_A[:, inv_perm])


def batch_H(P):
    return -(P * np.log(np.maximum(P, 1e-30))).sum(axis=-1)


def batch_kl(P, Q):
    return (P * (np.log(np.maximum(P, 1e-30)) - np.log(np.maximum(Q, 1e-30)))).sum(axis=-1)


print(
    f"Stats | H_T={batch_H(P_T).mean():.3f} | "
    f"Regime A (collapsed): H_S={batch_H(P_S_A).mean():.3f} (S-T={(batch_H(P_S_A)-batch_H(P_T)).mean():+.3f}), revKL={batch_kl(P_S_A, P_T).mean():.3f} | "
    f"Regime B (over-flat): H_S={batch_H(P_S_B).mean():.3f} (S-T={(batch_H(P_S_B)-batch_H(P_T)).mean():+.3f}), revKL={batch_kl(P_S_B, P_T).mean():.3f}",
    flush=True,
)


def ref_grads(P_S, P_T_ref):
    g_fwd = P_S - P_T_ref
    lr = np.log(np.maximum(P_S, 1e-30)) - np.log(np.maximum(P_T_ref, 1e-30))
    kl_st = (P_S * lr).sum(axis=-1, keepdims=True)
    g_rev = P_S * (lr - kl_st)
    lp_s = np.log(np.maximum(P_S, 1e-30))
    ent_s = -(P_S * lp_s).sum(axis=-1, keepdims=True)
    g_ent_up = P_S * (lp_s + ent_s)
    return g_fwd, g_rev, g_ent_up


gA_fwd, gA_rev, gA_ent = ref_grads(P_S_A, P_T)
gB_fwd, gB_rev, gB_ent = ref_grads(P_S_B, P_T)
gA_fwd_null = np.ascontiguousarray(gA_fwd[:, inv_perm])


def org_grad_exact(mode, M, M_T, P_S, P_T_ref, tau, loss_type="fwd"):
    if mode == "linear":
        s_S = mm(P_S, M_T)
        s_T = mm(P_T_ref, M_T)
    else:
        sqS = np.sqrt(np.maximum(P_S, 1e-30)).astype(np.float32)
        sqT = np.sqrt(np.maximum(P_T_ref, 1e-30)).astype(np.float32)
        s_S = mm(sqS, M_T)
        s_T = mm(sqT, M_T)

    q_S = softmax_np(s_S, tau)
    q_T = softmax_np(s_T, tau)
    if loss_type == "fwd":
        d_s = ((q_S - q_T) / tau).astype(np.float32)
    elif loss_type == "rev":
        lr = np.log(np.maximum(q_S, 1e-30)) - np.log(np.maximum(q_T, 1e-30))
        kl = (q_S * lr).sum(axis=-1, keepdims=True)
        d_s = ((q_S * (lr - kl)) / tau).astype(np.float32)
    elif loss_type == "js":
        m = 0.5 * (q_T + q_S)
        lr = np.log(np.maximum(q_S, 1e-30)) - np.log(np.maximum(m, 1e-30))
        e_lr = (q_S * lr).sum(axis=-1, keepdims=True)
        d_s = (0.5 * q_S * (lr - e_lr) / tau).astype(np.float32)

    g_in = mm(d_s, M)
    if mode == "linear":
        dot = (P_S * g_in).sum(axis=-1, keepdims=True)
        g_z = P_S * (g_in - dot)
    else:
        w = 0.5 * np.sqrt(np.maximum(P_S, 1e-30)) * g_in
        g_z = w - P_S * w.sum(axis=-1, keepdims=True)
    return g_z.astype(np.float32)


def cos_stats(g1, g2):
    n1 = np.linalg.norm(g1, axis=-1)
    n2 = np.linalg.norm(g2, axis=-1)
    c = (g1 * g2).sum(axis=-1) / np.maximum(n1 * n2, 1e-12)
    return float(c.mean()), float((c < 0).mean()), float((n1 / np.maximum(n2, 1e-12)).mean())


print(
    f"\n{'Method (loss)':28s} | {'A:cosFwd':>8s} {'A:cosRev':>8s} {'A:confR%':>8s} {'A:cosEnt':>8s} | "
    f"{'B:cosFwd':>8s} {'B:cosEnt':>8s} | {'Real-Null(A)':>12s} | {'||g||/||fwd||':>13s}",
    flush=True,
)
grad_configs = [
    ("M0_RawLog_1e-12", "fwd", 0.5, "M0_RawLog@0.5 (fwd)"),
    ("M0_RawLog_1e-12", "fwd", tok_taus["M0_RawLog_1e-12"], "M0_RawLog@cal (fwd)"),
    ("M1_SmoothPMI_a0.005", "fwd", tok_taus["M1_SmoothPMI_a0.005"], "M1_SmoothPMI_a0.005 (fwd)"),
    ("M2_SmoothPMI_a0.02", "fwd", tok_taus["M2_SmoothPMI_a0.02"], "M2_SmoothPMI_a0.02 (fwd)"),
    ("M3_SmoothPMI_a0.05", "fwd", tok_taus["M3_SmoothPMI_a0.05"], "M3_SmoothPMI_a0.05 (fwd)"),
    ("M4_DampPMI_c1e-3", "fwd", tok_taus["M4_DampPMI_c1e-3"], "M4_DampPMI_c1e-3 (fwd)"),
    ("M5_DampPMI_c2e-4", "fwd", tok_taus["M5_DampPMI_c2e-4"], "M5_DampPMI_c2e-4 (fwd)"),
    ("M6_IDF_PMI_a0.02", "fwd", tok_taus["M6_IDF_PMI_a0.02"], "M6_IDF_PMI_a0.02 (fwd)"),
    ("M7_DampPMI_RowL2", "fwd", tok_taus["M7_DampPMI_RowL2"], "M7_DampPMI_RowL2 (fwd)"),
    ("M8_LogLift_Cos", "fwd", tok_taus["M8_LogLift_Cos"], "M8_LogLiftCos (fwd)"),
    ("M9_Sqrt_CenterCos", "fwd", tok_taus["M9_Sqrt_CenterCos"], "M9_SqrtCenter (fwd)"),
    ("M2_SmoothPMI_a0.02", "rev", tok_taus["M2_SmoothPMI_a0.02"], "M2_SmoothPMI (revKL)"),
    ("M2_SmoothPMI_a0.02", "js", tok_taus["M2_SmoothPMI_a0.02"], "M2_SmoothPMI (JS)"),
    ("M4_DampPMI_c1e-3", "js", tok_taus["M4_DampPMI_c1e-3"], "M4_DampPMI (JS)"),
]

for key, ltype, tau, label in grad_configs:
    mode, M = transforms[key]
    M_T = M_T_cache[key]
    gA = org_grad_exact(mode, M, M_T, P_S_A, P_T, tau, ltype)
    gB = org_grad_exact(mode, M, M_T, P_S_B, P_T, tau, ltype)
    gA_null = org_grad_exact(mode, M, M_T, P_S_A_null, P_T_null, tau, ltype)

    cA_f, _, norm_r = cos_stats(gA, gA_fwd)
    cA_r, confA_r, _ = cos_stats(gA, gA_rev)
    cA_e, _, _ = cos_stats(gA, gA_ent)
    cB_f, _, _ = cos_stats(gB, gB_fwd)
    cB_e, _, _ = cos_stats(gB, gB_ent)
    cA_null_f, _, _ = cos_stats(gA_null, gA_fwd_null)
    gain = cA_f - cA_null_f

    results["part_b_grad"][label] = dict(
        A_cos_fwd=round(cA_f, 4),
        A_cos_rev=round(cA_r, 4),
        A_conf_rev_pct=round(confA_r * 100, 1),
        A_cos_ent=round(cA_e, 4),
        B_cos_fwd=round(cB_f, 4),
        B_cos_ent=round(cB_e, 4),
        A_null_cos_fwd=round(cA_null_f, 4),
        real_minus_null_A=round(gain, 4),
        norm_ratio=round(norm_r, 4),
    )
    print(
        f"{label:28s} | {cA_f:+8.4f} {cA_r:+8.4f} {confA_r*100:7.1f}% {cA_e:+8.4f} | "
        f"{cB_f:+8.4f} {cB_e:+8.4f} | {gain:+12.4f} | {norm_r:13.4f}",
        flush=True,
    )

print(f"\n=== [5] PART C: CHUNK-LEVEL (W=32 H>=0.5) -> TOKEN BACKPROP GRADIENT AUDIT [t={time.time()-t0:.1f}s] ===", flush=True)
ch_PT_list, ch_PSA_list, ch_PSB_list = [], [], []
ch_PT_null_list, ch_PSA_null_list = [], []
r_cs = np.random.default_rng(777)
for ids_c, p_c, oth_c, qi in grad_chunks:
    W = len(oth_c)
    PT_c = np.zeros((W, V), dtype=np.float32)
    for w in range(W):
        PT_c[w] = oth_c[w] * a_bar
        PT_c[w, ids_c[w]] = p_c[w]
    PT_c = np.maximum(PT_c, 1e-12)
    PT_c /= PT_c.sum(axis=-1, keepdims=True)
    ZT_c = np.log(PT_c)

    def mk_c(temp, s1, s2):
        ZS = ZT_c / temp
        for w in range(W):
            ZS[w, ids_c[w]] += r_cs.normal(0.0, s1, size=64).astype(np.float32)
            ZS[w, top2k_vocab] += r_cs.normal(0.0, s2, size=len(top2k_vocab)).astype(np.float32)
        ZS -= ZS.max(axis=-1, keepdims=True)
        PS = np.exp(ZS)
        PS /= PS.sum(axis=-1, keepdims=True)
        return PS.astype(np.float32)

    psa_c = mk_c(0.82, 0.35, 0.25)
    psb_c = mk_c(1.15, 0.30, 0.25)
    ch_PT_list.append(PT_c)
    ch_PSA_list.append(psa_c)
    ch_PSB_list.append(psb_c)
    ch_PT_null_list.append(np.ascontiguousarray(PT_c[:, inv_perm]))
    ch_PSA_null_list.append(np.ascontiguousarray(psa_c[:, inv_perm]))


def chunk_backprop_grad(mode, M, M_T, ch_PS_l, ch_PT_l, tau):
    all_gz = []
    for PS, PT in zip(ch_PS_l, ch_PT_l):
        W = len(PS)
        pbS = PS.mean(axis=0, keepdims=True)
        pbT = PT.mean(axis=0, keepdims=True)
        if mode == "linear":
            sS = mm(pbS, M_T)
            sT = mm(pbT, M_T)
            qS = softmax_np(sS, tau)
            qT = softmax_np(sT, tau)
            d_s = ((qS - qT) / tau).astype(np.float32)
            g_pbar = mm(d_s, M) / W
        else:
            sqS = np.sqrt(np.maximum(pbS, 1e-30)).astype(np.float32)
            sqT = np.sqrt(np.maximum(pbT, 1e-30)).astype(np.float32)
            sS = mm(sqS, M_T)
            sT = mm(sqT, M_T)
            qS = softmax_np(sS, tau)
            qT = softmax_np(sT, tau)
            d_s = ((qS - qT) / tau).astype(np.float32)
            g_pbar = (0.5 / sqS) * mm(d_s, M) / W
        dot = (PS * g_pbar).sum(axis=-1, keepdims=True)
        gz = PS * (g_pbar - dot)
        all_gz.append(gz)
    return np.concatenate(all_gz, axis=0)


all_PT = np.concatenate(ch_PT_list, axis=0)
all_PSA = np.concatenate(ch_PSA_list, axis=0)
all_PSB = np.concatenate(ch_PSB_list, axis=0)
cgA_fwd, cgA_rev, cgA_ent = ref_grads(all_PSA, all_PT)
cgB_fwd, cgB_rev, cgB_ent = ref_grads(all_PSB, all_PT)
cgA_fwd_null = np.ascontiguousarray(cgA_fwd[:, inv_perm])

print(
    f"{'Chunk32 Method':28s} | {'A:cosFwd':>8s} {'A:cosRev':>8s} {'A:confR%':>8s} {'A:cosEnt':>8s} | "
    f"{'B:cosFwd':>8s} {'B:cosEnt':>8s} | {'Real-Null(A)':>12s} | {'||g||/||fwd||':>13s}",
    flush=True,
)
for key in [
    "M0_RawLog_1e-12",
    "M2_SmoothPMI_a0.02",
    "M3_SmoothPMI_a0.05",
    "M4_DampPMI_c1e-3",
    "M6_IDF_PMI_a0.02",
    "M9_Sqrt_CenterCos",
]:
    mode, M = transforms[key]
    M_T = M_T_cache[key]
    tau = chunk_taus[key]
    gA = chunk_backprop_grad(mode, M, M_T, ch_PSA_list, ch_PT_list, tau)
    gB = chunk_backprop_grad(mode, M, M_T, ch_PSB_list, ch_PT_list, tau)
    gA_n = chunk_backprop_grad(mode, M, M_T, ch_PSA_null_list, ch_PT_null_list, tau)
    cA_f, _, nr = cos_stats(gA, cgA_fwd)
    cA_r, confA_r, _ = cos_stats(gA, cgA_rev)
    cA_e, _, _ = cos_stats(gA, cgA_ent)
    cB_f, _, _ = cos_stats(gB, cgB_fwd)
    cB_e, _, _ = cos_stats(gB, cgB_ent)
    cA_nf, _, _ = cos_stats(gA_n, cgA_fwd_null)
    gain = cA_f - cA_nf
    results["part_c_chunk_grad"][key] = dict(
        A_cos_fwd=round(cA_f, 4),
        A_cos_rev=round(cA_r, 4),
        A_conf_rev_pct=round(confA_r * 100, 1),
        A_cos_ent=round(cA_e, 4),
        B_cos_fwd=round(cB_f, 4),
        B_cos_ent=round(cB_e, 4),
        A_null_cos_fwd=round(cA_nf, 4),
        real_minus_null_A=round(gain, 4),
        norm_ratio=round(nr, 4),
    )
    print(
        f"{'Ch32_' + key:28s} | {cA_f:+8.4f} {cA_r:+8.4f} {confA_r*100:7.1f}% {cA_e:+8.4f} | "
        f"{cB_f:+8.4f} {cB_e:+8.4f} | {gain:+12.4f} | {nr:13.4f}",
        flush=True,
    )

print(f"\n=== [6] PART D: K SCALING (512 vs 2048 vs 4096) ON M4_DampPMI_c1e-3 & M2_SmoothPMI_a0.02 [t={time.time()-t0:.1f}s] ===", flush=True)
bg_t = torch.from_numpy(a_bar)
log_bg_t = torch.log(bg_t.clamp_min(1e-12))
w_damp_t = 1.0 / (1.0 + bg_t / 1e-3)
A_4096 = np.array(mp[4000:8096], dtype=np.float32, copy=True)

for K in [512, 2048, 4096]:
    Ak = torch.from_numpy(A_4096[:K])
    al2_k = np.array([meta[4000 + i][2] for i in range(K)])
    al3_k = np.array([meta[4000 + i][3] for i in range(K)])

    am = 0.98 * Ak + 0.02 * bg_t.unsqueeze(0)
    am = am / am.sum(dim=-1, keepdim=True)
    pmi = am.log() - log_bg_t.unsqueeze(0)

    for variant, M_t in [("SmoothPMI_a0.02", pmi), ("DampPMI_c1e-3", pmi * w_damp_t.unsqueeze(0))]:
        M_np = M_t.numpy()
        M_T_np = np.ascontiguousarray(M_np.T)

        sc_s = score_dense_fast("linear", M_T_np, seq_he)
        tau_s = calibrate_tau(sc_s, target_h=4.0)
        tm_s = topic_metrics(sc_s, tau_s, query_l2, query_l3, al2_k, al3_k)
        ret_s = half_retrieval(score_dense_fast("linear", M_T_np, seq_h1), score_dense_fast("linear", M_T_np, seq_h2), tau_s)

        tau_tok_k = calibrate_tau(score_dense_fast("linear", M_T_np, P_T), target_h=4.0)
        gA_k = org_grad_exact("linear", M_np, M_T_np, P_S_A, P_T, tau_tok_k, "fwd")
        cA_f, _, _ = cos_stats(gA_k, gA_fwd)
        cA_r, conf_r, _ = cos_stats(gA_k, gA_rev)

        tag_k = f"{variant}_K{K}"
        results["part_d_k_scaling"][tag_k] = dict(
            seq_top5L2=tm_s["top5L2"],
            seq_liftL2=tm_s["top5L2_lift"],
            seq_top5L3=tm_s["top5L3"],
            seq_liftL3=tm_s["top5L3_lift"],
            half_R1=ret_s["R1"],
            half_R5=ret_s["R5"],
            half_MRR=ret_s["MRR"],
            tok_A_cos_fwd=round(cA_f, 4),
            tok_A_cos_rev=round(cA_r, 4),
            tok_A_conf_rev=round(conf_r * 100, 1),
        )
        print(
            f"{tag_k:22s} | Seq top5L2={tm_s['top5L2']:.4f} ({tm_s['top5L2_lift']:.2f}x) "
            f"top5L3={tm_s['top5L3']:.4f} ({tm_s['top5L3_lift']:.2f}x) | "
            f"Half R1={ret_s['R1']:.2f} R5={ret_s['R5']:.2f} MRR={ret_s['MRR']:.3f} | "
            f"TokGrad cosFwd={cA_f:+.4f} cosRev={cA_r:+.4f} conf={conf_r*100:.1f}%",
            flush=True,
        )

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved full results to {OUT_JSON} | Total wall time: {time.time()-t0:.1f}s", flush=True)

