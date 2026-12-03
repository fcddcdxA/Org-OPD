"""ORG-OPD: online relation distillation against a merged offline full-vocab bank.

Rethinking-OPD FSDP text path: remove_padding, Ulysses SP=1, Top-K OPD.
Use raw next-token softmax (teacher/student temperature=1), FP32 pooling.
No extra model forward. A dense auxiliary logits gradient is still required.
"""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _fingerprint(model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    pairs = sorted(tok.get_vocab().items(), key=lambda kv: (kv[1], kv[0]))
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=2)
def _bank(path):
    path = Path(path)
    mat = np.load(path, mmap_mode='r', allow_pickle=False)
    meta = json.loads((path.parent / 'config.json').read_text())
    ids = json.loads((path.parent / 'anchor_ids.json').read_text())
    if meta['format'] not in ('hybrid', 'full'):
        raise ValueError('ORG requires full-vocabulary mean_probs, not fixed/topk')
    if mat.ndim != 2 or mat.shape != (len(ids), int(meta['vocab_size'])) or mat.dtype != np.float32:
        raise ValueError('ORG invalid bank shape or dtype')
    if len(ids) != len(set(ids)) or len(ids) < 2:
        raise ValueError('ORG anchor IDs must be unique; need >=2 anchors')
    return mat, meta


@lru_cache(maxsize=4)
def validate_bank(path, teacher, student, mode):
    mat, meta = _bank(path)
    # Avoid silently using a different model or thinking mode as reference.
    if str(Path(meta['model']).expanduser().resolve()) != str(Path(teacher).expanduser().resolve()):
        raise ValueError(f"ORG bank teacher differs: {meta['model']} vs {teacher}. Use bank built with this teacher checkpoint.")
    if meta['mode'] != mode:
        raise ValueError(f"ORG bank mode {meta['mode']} != online {mode}")
    for name in (teacher, student):
        if _fingerprint(name) != meta['tokenizer_sha256']:
            raise ValueError(f'ORG tokenizer ID mapping mismatch: {name}')
    # Offline builder excludes an appended EOS. Exclude only the terminal EOS
    # from the online relation mask, never from the baseline OPD response mask.
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(student)
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    try:
        e = GenerationConfig.from_pretrained(student).eos_token_id
        if isinstance(e, int):
            eos.add(e)
        elif e is not None:
            eos.update(e)
    except OSError:
        pass
    return len(mat), tuple(sorted(eos))


def make_org_cfg(path, teacher, student, mode, step, count=64, seed=42,
                 weight=0.1, tau=0.5, chunk_size=128,
                 teacher_temperature=1., student_temperature=1., eps=1e-12):
    """Driver-only: choose one subset for all samples, all worker ranks, this step."""
    path = str(Path(path).expanduser().resolve())
    if not math.isclose(float(teacher_temperature), 1.) or not math.isclose(float(student_temperature), 1.):
        raise ValueError('ORG v2 requires teacher and student temperature=1 (matches the saved raw probabilities)')
    if not all(math.isfinite(x) for x in (weight, tau, eps)) or weight < 0 or tau <= 0 or eps <= 0 or eps >= 1 or chunk_size <= 0 or seed < 0 or step < 0:
        raise ValueError('ORG invalid configuration')
    n, eos_ids = validate_bank(path, teacher, student, mode)
    if not 2 <= count <= n:
        raise ValueError(f'ORG anchor count must be 2..{n}')
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    rows = np.sort(rng.choice(n, size=count, replace=False)).tolist()
    return dict(anchor_path=path, anchor_rows=rows, weight=float(weight), tau=float(tau),
                chunk_size=int(chunk_size), eps=float(eps), step=int(step), eos_ids=list(eos_ids))


@lru_cache(maxsize=2)
def _log_anchors(path, rows, eps, device):
    mat, _ = _bank(path)
    # Copy only selected rows from the 10K memory-mapped CPU bank to GPU.
    a = np.array(mat[list(rows)], dtype=np.float32, copy=True)
    if not np.isfinite(a).all() or (a < 0).any() or not np.allclose(a.sum(-1), 1., atol=5e-4, rtol=0):
        raise ValueError('ORG invalid selected anchor probabilities')
    a = torch.from_numpy(a).to(device=device)
    # Smooth underflow zeros, then normalize. Both teacher/student use identical anchors.
    a = a.clamp_min(eps)
    a = a / a.sum(-1, keepdim=True)
    return a.log()


def org_response_mask(response_mask, responses, cfg):
    """Relation-only mask: exclude appended terminal EOS, preserving OPD mask."""
    valid = response_mask.bool()
    if valid.shape != responses.shape:
        raise ValueError('ORG response IDs/mask mismatch')
    if not cfg.get('eos_ids') or valid.shape[-1] == 0:
        return valid
    eos = torch.zeros_like(valid)
    for token in cfg['eos_ids']:
        eos |= responses == token
    pos = torch.arange(valid.shape[-1], device=valid.device)
    last = torch.where(valid, pos, -1).amax(-1, keepdim=True)
    return valid & ~((pos == last) & eos)


def _packed_positions(response_mask, indices, seqlen):
    """Match the original logits[:, -response_length-1:-1] next-token shift."""
    b, r = response_mask.shape
    if r <= 0 or seqlen <= r:
        raise ValueError('ORG invalid response/prompt length')
    pred = torch.zeros((b, seqlen), dtype=torch.bool, device=response_mask.device)
    pred[:, -r-1:-1] = response_mask.bool()
    indices = indices.reshape(-1).long()
    positions = pred.flatten()[indices].nonzero(as_tuple=True)[0]
    rows = indices[positions] // seqlen
    counts = response_mask.bool().sum(-1)
    observed = torch.zeros_like(counts).index_add_(0, rows, torch.ones_like(rows))
    if not torch.equal(observed, counts):
        raise ValueError('ORG response_mask does not align with packed next-token positions')
    return positions, rows, counts


def _token_positions(response_mask, indices, seqlen):
    """
    获取有效回答 token 对应的 packed logits 位置，
    以及它们在 [B, L] 中的位置。
    """
    pos, rows, _ = _packed_positions(
        response_mask, indices, seqlen
    )

    r = response_mask.size(-1)

    cols = (
        indices.reshape(-1)
        .long()
        .index_select(0, pos)
        % seqlen
    )

    dst = rows * r + cols - (seqlen - r - 1)

    return pos, dst


def _token_scores(logits, positions, dst, loga, b, r, chunk):
    """
    每个有效 token 独立计算与 K 个离线参照的关系。

    logits: [N, V]
    loga:   [K, V]
    return: [B, L, K]
    """
    out = torch.zeros(
        (b * r, loga.size(0)),
        dtype=torch.float32,
        device=logits.device,
    )

    with torch.autocast(
        device_type=logits.device.type,
        enabled=False,
    ):
        for start in range(0, positions.numel(), chunk):

            ix = positions[start:start + chunk]

            p = logits.index_select(
                0, ix
            ).float().softmax(-1)

            scores = p @ loga.T

            out.index_copy_(
                0,
                dst[start:start + chunk],
                scores,
            )

    return out.view(b, r, -1)

class _TokenRelationScores(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, positions, dst, loga, b, r, chunk):

        ctx.save_for_backward(
            logits, positions, dst, loga
        )

        ctx.chunk = chunk

        return _token_scores(
            logits, positions, dst, loga, b, r, chunk
        )

    @staticmethod
    def backward(ctx, grad_out):

        logits, positions, dst, loga = ctx.saved_tensors

        grad_logits = torch.zeros_like(logits)

        grad_scores = grad_out.reshape(
            -1, loga.size(0)
        ).float()

        with torch.autocast(
            device_type=logits.device.type,
            enabled=False,
        ):
            for start in range(
                0, positions.numel(), ctx.chunk
            ):

                ix = positions[start:start + ctx.chunk]

                p = logits.index_select(
                    0, ix
                ).float().softmax(-1)

                g = grad_scores.index_select(
                    0, dst[start:start + ctx.chunk]
                ) @ loga

                grad = p * (
                    g - (p * g).sum(-1, keepdim=True)
                )

                grad_logits.index_copy_(
                    0, ix, grad.to(logits.dtype)
                )

        return grad_logits, None, None, None, None, None, None


def _relation_from_logits(
    logits,
    response_mask,
    indices,
    seqlen,
    cfg,
    train,
):

    if logits.ndim != 2 or logits.size(0) != indices.numel():
        raise ValueError("ORG packed logits mismatch")

    loga = _log_anchors(
        cfg["anchor_path"],
        tuple(cfg["anchor_rows"]),
        cfg["eps"],
        logits.device,
    )

    if logits.size(-1) != loga.size(-1):
        raise ValueError(
            "ORG online vocabulary != offline bank vocabulary"
        )

    positions, dst = _token_positions(
        response_mask,
        indices,
        seqlen,
    )

    b, r = response_mask.shape

    chunk = int(cfg["chunk_size"])

    if train:

        scores = _TokenRelationScores.apply(
            logits,
            positions,
            dst,
            loga,
            b,
            r,
            chunk,
        )

    else:

        with torch.no_grad():

            scores = _token_scores(
                logits.detach(),
                positions,
                dst,
                loga,
                b,
                r,
                chunk,
            )

    with torch.autocast(
        device_type=logits.device.type,
        enabled=False,
    ):

        return F.log_softmax(
            scores / cfg["tau"],
            dim=-1,
        )


def student_relation_from_packed_logits(logits, response_mask, indices, seqlen, cfg):
    return _relation_from_logits(logits, response_mask, indices, seqlen, cfg, train=cfg['weight'] > 0)


@torch.no_grad()
def teacher_relation_from_packed_logits(logits, response_mask, indices, seqlen, cfg):
    return _relation_from_logits(logits, response_mask, indices, seqlen, cfg, train=False)


def org_training_mask(batch):

    teacher_mask = batch["org_teacher_mask"].bool()

    student_mask = batch["response_mask"].bool()

    if teacher_mask.shape != student_mask.shape:
        raise ValueError(
            "ORG teacher/actor response masks differ in shape"
        )

    mask = teacher_mask & student_mask

    fmt = batch.get("format_mask", None)

    if fmt is not None:

        if fmt.numel() != mask.size(0):
            raise ValueError(
                "ORG format_mask must have one value per response"
            )

        mask = mask & fmt.reshape(-1, 1).bool()

    return mask

@torch.no_grad()
def org_minibatch_normalizer(batch, device):

    n = org_training_mask(batch).sum(
        dtype=torch.int64
    ).to(device=device)

    world = 1

    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):

        world = torch.distributed.get_world_size()

        torch.distributed.all_reduce(
            n,
            op=torch.distributed.ReduceOp.SUM,
        )

    return world / max(int(n.item()), 1)

@torch.no_grad()
def _sample_pair_agreement(
    s,
    t,
    max_tokens=256,
    max_pairs=256,
):

    n, k = t.shape

    if not n or k < 2:
        return 0.0, 0.0

    rng = np.random.default_rng(2026)

    rows = rng.choice(
        n,
        size=min(n, max_tokens),
        replace=False,
    )

    j = rng.integers(
        0, k, size=max_pairs
    )

    other = rng.integers(
        0, k - 1, size=max_pairs
    )

    other += other >= j

    rows, j, other = (
        torch.as_tensor(
            x,
            dtype=torch.long,
            device=t.device,
        )
        for x in (rows, j, other)
    )

    ts = t.index_select(0, rows)
    ss = s.index_select(0, rows)

    dt = ts[:, j] - ts[:, other]
    ds = ss[:, j] - ss[:, other]

    use = dt.abs() > 1e-5

    pair = (
        (
            (dt * ds > 0).float()
            + 0.5 * (ds == 0).float()
        ) * use
    ).sum() / use.sum().clamp_min(1)

    return pair.item(), use.float().mean().item()

def org_loss(
    student_logr,
    teacher_logr,
    response_mask,
    gate_mask=None,
):

    # 检查师生关系分布的形状
    if (
        student_logr.ndim != 3
        or student_logr.shape != teacher_logr.shape
    ):

        raise ValueError(
            f"ORG token relation shape mismatch: "
            f"{student_logr.shape} vs {teacher_logr.shape}"
        )

    # 检查 mask 形状
    if response_mask.shape != student_logr.shape[:2]:
        raise ValueError(
            "ORG token relation/mask mismatch"
        )

    # 全部原始有效 Token
    valid = response_mask.bool()

    # 如果没有启用门控，则恢复原始 ORG
    if gate_mask is None:
        gate_mask = valid

    if gate_mask.shape != valid.shape:
        raise ValueError("ORG gate/mask shape mismatch")

    # 每个有效 Token 是否参与关系蒸馏
    active = gate_mask.bool()[valid]

    # [B, L, K] -> [N, K]
    s = student_logr[valid].float()

    t = teacher_logr.detach()[valid].float()

    # 注意：这里仍然是全部有效 Token 数量
    n = max(s.size(0), 1)

    # 计算每个有效 Token 的 ORG KL
    per_token_kl = (
        t.exp() * (t - s)
    ).sum(dim=-1)

    # 仅对通过熵门控的 Token 产生 ORG 梯度
    # 但分母仍然是全部有效 Token 数量
    loss = per_token_kl[active].sum() / n

    # 以下为日志指标，不参与梯度计算
    with torch.no_grad():

        top1 = (
            t.argmax(-1) == s.argmax(-1)
        ).float().sum() / n

        pair, fraction = _sample_pair_agreement(
            s.detach(), t
        )

        h = -(t.exp() * t).sum() / n

    return loss, {
        "actor/org_loss": loss.detach().item(),
        "actor/org_top1_agreement": top1.item(),
        "actor/org_pair_agreement": pair,
        "actor/org_pair_valid_fraction": fraction,
        "actor/org_teacher_entropy": h.item(),

        # 全部有效 Token 数，必须保持原来的含义
        "actor/org_valid_tokens": int(s.size(0)),

        # 新增：通过熵门控的 Token 数
        "actor/org_active_tokens": int(active.sum().item()),

        # 新增：通过熵门控的 Token 比例
        "actor/org_active_fraction": (
            active.sum().item() / n
        ),

        # 新增：不进行门控时的 ORG Loss
        "actor/org_ungated_loss": (
            per_token_kl.detach().sum() / n
        ).item(),

        # 新增：仅在选中 Token 上计算的平均 Loss
        # 仅用于日志观察，不参与训练
        "actor/org_active_loss": (
            per_token_kl.detach()[active].sum()
            / max(int(active.sum().item()), 1)
        ).item(),
    }
