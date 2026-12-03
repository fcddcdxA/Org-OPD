#!/usr/bin/env python3
"""Build a reusable DeepMath offline probability bank. No answer generation/training.

sample -> (optional support) -> score. Run the same manifest for each model/mode.
The default fixed representation is an exact projection onto shared IDs + OTHER,
up to numerical precision. topk is sparse/truncated and not a full KL reference.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata as im
import json
import os
from pathlib import Path
import re
import sys

import numpy as np


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def package_version(name):
    try:
        return im.version(name)
    except im.PackageNotFoundError:
        return None


def load_manifest(path):
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty manifest or duplicate IDs')
    for r in rows:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', str(r['id'])):
            raise ValueError('Unsafe manifest ID')
    return rows


def normalize_solution(text):
    # Keep all reasoning and final answer text. Only remove explicit think wrappers.
    return text.replace('<think>', '').replace('</think>', '\n\n').strip()


def sample(args):
    from datasets import load_dataset
    source = Path(args.data)
    files = sorted(source.rglob('*.parquet')) if source.is_dir() else [source]
    if not files or not all(p.is_file() for p in files):
        raise FileNotFoundError(f'No parquet shards in {source}')
    out = Path(args.manifest)
    if out.exists():
        raise FileExistsError(f'{out} already exists; reuse it or choose a new filename')
    ds = load_dataset('parquet', data_files=[str(p) for p in files], split='train')
    required = {'question', 'final_answer'}
    solution_fields = [f'r1_solution_{i}' for i in (1, 2, 3) if f'r1_solution_{i}' in ds.column_names]
    if not required.issubset(ds.column_names) or not solution_fields:
        raise ValueError(f'Unexpected DeepMath schema: {ds.column_names}')
    # Uniform random order over ALL source rows; first n eligible distinct questions.
    indices = np.random.default_rng(args.seed).permutation(len(ds))
    selected, seen = [], set()
    for idx in indices:
        row = ds[int(idx)]
        question = row.get('question')
        if not isinstance(question, str) or not question.strip() or row.get('final_answer') is None:
            continue
        question = question.strip()
        if question in seen:
            continue
        for field in solution_fields:
            raw = row.get(field)
            if isinstance(raw, str) and normalize_solution(raw):
                solution = normalize_solution(raw)
                break
        else:
            continue
        seen.add(question)
        selected.append({'id': f'{len(selected):05d}', 'source_row': int(idx),
                         'question': question, 'answer': solution, 'answer_raw': raw,
                         'final_answer': str(row['final_answer']), 'solution_field': field,
                         'difficulty': row.get('difficulty'), 'topic': row.get('topic')})
        if len(selected) == args.n:
            break
    if len(selected) != args.n:
        raise RuntimeError(f'Only {len(selected)} eligible distinct questions')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, out)
    write_json(out.with_suffix('.meta.json'), {'n': len(selected), 'seed': args.seed,
               'source_rows': len(ds), 'source_files': [str(p.resolve()) for p in files],
               'sampling': 'random permutation, first n nonempty distinct questions; first available R1 solution',
               'manifest_sha256': sha256(out)})
    print(f'Saved {len(selected)} anchors to {out}')


def get_tokenizer(model, trust=False):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, trust_remote_code=trust)


def tokenizer_fingerprint(tok):
    # Hash ID->piece mapping (includes added tokens), not the model weights.
    pairs = sorted(tok.get_vocab().items(), key=lambda kv: (kv[1], kv[0]))
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def vocab_size(model, trust=False):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model, trust_remote_code=trust)
    return int(getattr(getattr(cfg, 'text_config', cfg), 'vocab_size'))


def support(args):
    rows = load_manifest(args.manifest)
    tok = get_tokenizer(args.tokenizer, args.trust_remote_code)
    v = vocab_size(args.tokenizer, args.trust_remote_code)
    counts = Counter()
    for start in range(0, len(rows), 128):
        ids = tok([r['answer'] for r in rows[start:start+128]], add_special_tokens=False,
                  return_attention_mask=False, verbose=False)['input_ids']
        for seq in ids:
            counts.update(seq)
    excluded = set(tok.all_special_ids)
    items = sorted(((i, c) for i, c in counts.items() if i not in excluded and 0 <= i < v),
                   key=lambda ic: (-ic[1], ic[0]))
    if len(items) < args.size or args.size >= v:
        raise ValueError('Not enough distinct tokens, or support covers entire vocabulary')
    ids = [int(i) for i, _ in items[:args.size]]
    if Path(args.output).exists():
        raise FileExistsError('Support already exists; reuse it for all models')
    write_json(args.output, {'token_ids': ids, 'vocab_size': v, 'tokenizer_sha256': tokenizer_fingerprint(tok),
                            'manifest_sha256': sha256(args.manifest), 'selection': 'frequency in fixed reference answers',
                            'tokenizer': args.tokenizer})
    print(f'Saved shared support ({len(ids)} tokens + OTHER) to {args.output}')


def render_prompt(tok, question, args):
    question = question if not args.instruction else question + '\n\n' + args.instruction
    if args.mode == 'raw':
        return question + '\n\nAnswer:\n'
    messages = ([{'role': 'system', 'content': args.system_prompt}] if args.system_prompt else [])
    messages += [{'role': 'user', 'content': question}]
    opts = dict(tokenize=False, add_generation_prompt=True)
    if args.mode == 'default':
        return tok.apply_chat_template(messages, **opts)
    # Refuse to silently claim that a template without a thinking switch supports it.
    think = tok.apply_chat_template(messages, **opts, enable_thinking=True)
    nothink = tok.apply_chat_template(messages, **opts, enable_thinking=False)
    if think == nothink:
        raise ValueError('This chat template does not distinguish think/nothink; use --mode default or raw')
    if args.mode == 'nothink':
        return nothink
    # Qwen3 hybrid template: the generation prompt in think mode ends at assistant header;
    # prefill the opening think marker to score the SAME reference text as reasoning.
    # Other templates that already prefill a thinking marker are left unchanged.
    if '<think>' in nothink and '</think>' in nothink:
        if think.rstrip().endswith('assistant') and nothink.startswith(think):
            suffix = nothink[len(think):]
            if suffix.startswith('<think>'):
                think += '<think>\n'
    return think


def prepare(row, tok, args):
    prompt = render_prompt(tok, row['question'], args)
    # Tokenize the prefix and continuation separately: matches autoregressive rollout
    # convention and prevents a BPE merge across the prefix/answer boundary.
    p = tok.encode(prompt, add_special_tokens=False)
    a = tok.encode(row['answer'], add_special_tokens=False)
    if not p or not a:
        raise ValueError(f'Empty token sequence for {row["id"]}')
    original = len(a)
    budget = args.max_model_len - len(p) - 1  # one dummy vLLM decode token
    if args.max_answer_tokens > 0:
        budget = min(budget, args.max_answer_tokens)
    if budget < 1:
        raise ValueError(f'Prompt too long for {row["id"]}; increase --max-model-len')
    if len(a) > budget:
        if not args.truncate:
            raise ValueError(f'Anchor {row["id"]} answer length {len(a)} exceeds budget {budget}. '
                             'Increase length or explicitly use --truncate (records truncation).')
        a = a[:budget]
    return {'row': row, 'prompt': prompt, 'prompt_ids': p, 'answer_ids': a,
            'ids': p + a, 'original_answer_tokens': original}


def log_other(logp):
    # Compute remaining mass with float64 and expm1 for stability. Tiny numerical
    # overshoot is clamped; the model distribution is not renormalized within support.
    mass = np.exp(logp.astype(np.float64)).sum(axis=-1)
    if np.any(mass > 1.0005):
        raise ValueError(f'Probability mass > 1: {mass.max()}')
    tail = np.maximum(1.0 - mass, 0.0)
    with np.errstate(divide='ignore'):
        return np.log(tail).astype(np.float32)


def check_logprobs(lp):
    if np.isnan(lp).any() or np.isposinf(lp).any() or np.any(lp > 0.001):
        raise ValueError('Invalid log probabilities')


def fixed_from_selected(lp, actual):
    lp = np.asarray(lp, dtype=np.float32)
    check_logprobs(lp)
    out = np.concatenate([lp, log_other(lp)[:, None]], axis=1)
    probs = np.exp(out.astype(np.float64))
    mean = probs.mean(axis=0).astype(np.float32)
    if not np.allclose(probs.sum(1), 1, atol=5e-4):
        raise ValueError('Invalid fixed distribution mass')
    return {'token_logprobs': out, 'mean_probs': mean,
            'actual_token_logprobs': np.asarray(actual, dtype=np.float32)}


def as_logp(x):
    return float(x.logprob if hasattr(x, 'logprob') else x)


def vllm_result(output, item, args, v, support_ids):
    L, P = len(item['answer_ids']), len(item['prompt_ids'])
    actual_ids = item['answer_ids']
    if args.format == 'fixed':
        vals = getattr(output, 'prompt_token_id_logprobs', None)
        if vals is None:
            raise RuntimeError('vLLM did not return prompt_token_id_logprobs; use HF fallback')
        arr = np.asarray(vals, dtype=np.float32)
        if arr.shape != (L, len(support_ids)+1):
            raise RuntimeError(f'Unexpected selected logprobs shape {arr.shape}')
        actual = arr[:, -1].copy()
        id_to_col = {int(token_id): k for k, token_id in enumerate(support_ids)}
        for t, token_id in enumerate(actual_ids):
            if token_id in id_to_col:
                actual[t] = arr[t, id_to_col[token_id]]
        return fixed_from_selected(arr[:, :-1], actual)
    rows = output.prompt_logprobs
    if rows is None or len(rows) != P + L:
        raise RuntimeError('Unexpected vLLM prompt_logprobs length')
    if args.format == 'full':
        lp = np.empty((L, v), dtype=np.float32)
        for t in range(L):
            row = rows[P+t]
            if row is None or len(row) != v:
                raise RuntimeError(f'Expected all {v} IDs, got {0 if row is None else len(row)}')
            lp[t].fill(np.nan)
            for k, x in row.items():
                lp[t, int(k)] = as_logp(x)
        check_logprobs(lp)
        probs = np.exp(lp)  # raw probs; float32 average before storage quantization
        if not np.allclose(probs.sum(1), 1, atol=5e-4):
            raise ValueError('Full distribution mass is not 1')
        return {'token_logprobs': lp, 'mean_probs': probs.mean(0, dtype=np.float32),
                'actual_token_logprobs': lp[np.arange(L), actual_ids].copy()}
    # Legacy-compatible top-k: each row has its own support. This is NOT a shared
    # categorical partition, so the pooled lower bounds are not exact full means.
    K = args.topk + 1
    ids = np.full((L, K), -1, dtype=np.int32)
    lp = np.full((L, K), -np.inf, dtype=np.float32)
    actual = np.empty(L, dtype=np.float32)
    for t in range(L):
        row = rows[P+t]
        if row is None or actual_ids[t] not in row or len(row) > K:
            raise RuntimeError('Missing actual token or unexpected top-k length')
        pairs = sorted(((int(k), as_logp(x)) for k, x in row.items()), key=lambda x: (-x[1], x[0]))
        ids[t, :len(pairs)] = [x[0] for x in pairs]
        lp[t, :len(pairs)] = [x[1] for x in pairs]
        actual[t] = as_logp(row[actual_ids[t]])
    check_logprobs(lp)
    tail = np.exp(log_other(lp)).astype(np.float32)
    valid = ids >= 0
    lower = np.bincount(ids[valid], weights=np.exp(lp[valid]), minlength=v) / L
    return {'token_topk_ids': ids, 'token_topk_logprobs': lp,
            'token_other_probs': tail, 'mean_probs_lower_bound': lower.astype(np.float32),
            'mean_unresolved_mass': np.asarray(tail.mean(), np.float32),
            'actual_token_logprobs': actual}


def make_vllm(args, v, support_ids):
    if args.format == 'fixed':
        os.environ.setdefault('VLLM_USE_V2_MODEL_RUNNER', '1')
    from vllm import LLM, SamplingParams
    if args.format == 'fixed':
        try:
            SamplingParams(prompt_logprob_token_ids=np.zeros((1, 1), np.int32), prompt_logprob_start=0, max_tokens=1)
        except (TypeError, ValueError) as e:
            raise RuntimeError('Installed vLLM lacks selected-ID prompt scoring. Use --backend hf; '
                               'do not upgrade the working OPD environment just for this.') from e
    limit = -1 if args.format == 'full' else (len(support_ids)+1 if args.format == 'fixed' else args.topk)
    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp,
              trust_remote_code=args.trust_remote_code, max_model_len=args.max_model_len,
              max_logprobs=limit, enable_prefix_caching=False,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=args.batch_size, logprobs_mode='raw_logprobs')

    def run(items):
        prompts = [{'prompt_token_ids': item['ids']} for item in items]
        params = []
        for item in items:
            if args.format == 'fixed':
                L = len(item['answer_ids'])
                ids = np.empty((L, len(support_ids)+1), dtype=np.int32)
                ids[:, :-1] = support_ids
                in_support = set(support_ids.tolist())
                ids[:, -1] = [i if i not in in_support else -1 for i in item['answer_ids']]
                params.append(SamplingParams(max_tokens=1, temperature=0, detokenize=False,
                              prompt_logprob_token_ids=ids,
                              prompt_logprob_start=len(item['prompt_ids'])-1))
            else:
                if args.format == 'full' and len(item['ids'])*v > args.max_vllm_full_elements:
                    raise RuntimeError('Full-vocab vLLM Python output is too large. Use --backend hf '
                                       'or explicitly raise --max-vllm-full-elements after checking memory.')
                params.append(SamplingParams(max_tokens=1, temperature=0, detokenize=False,
                              prompt_logprobs=-1 if args.format == 'full' else args.topk))
        outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(outputs) != len(items):
            raise RuntimeError('Output count mismatch')
        for output, item in zip(outputs, items):
            if list(output.prompt_token_ids) != item['ids']:
                raise RuntimeError('Prompt token alignment mismatch')
            yield vllm_result(output, item, args, v, support_ids)
    return run


def make_hf(args, v, support_ids, tok):
    import torch
    from transformers import AutoModelForCausalLM
    if args.tp != 1:
        raise ValueError('HF backend uses one GPU per process; shard across GPUs instead of --tp')
    if args.format == 'topk':
        raise ValueError('Use vLLM for topk; HF supports full, fixed, hybrid')
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
               trust_remote_code=args.trust_remote_code, attn_implementation=args.attn_implementation).to('cuda').eval()
    device = next(model.parameters()).device
    support_t = None if support_ids is None else torch.tensor(support_ids, device=device, dtype=torch.long)
    if support_ids is not None:
        other_mask = torch.ones(v, dtype=torch.bool, device=device)
        other_mask[support_t] = False
    else:
        other_mask = None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        pad_id = 0

    @torch.inference_mode()
    def run(items):
        max_len = max(len(i['ids']) for i in items)
        ids = torch.full((len(items), max_len), pad_id, device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for n, item in enumerate(items):
            l = len(item['ids'])
            ids[n, :l] = torch.tensor(item['ids'], device=device)
            mask[n, :l] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).logits
        if logits.size(-1) != v:
            raise ValueError(f'Unexpected output vocabulary {logits.size(-1)} != {v}')
        results = []
        for n, item in enumerate(items):
            P, L = len(item['prompt_ids']), len(item['answer_ids'])
            width = v if args.format in ('full', 'hybrid') else len(support_ids)+1
            hybrid = args.format == 'hybrid'
            token_width = args.topk if hybrid else width
            storage = np.empty((L, token_width), dtype=np.dtype(args.storage_dtype))
            top_ids = np.empty((L, token_width), dtype=np.int32) if hybrid else None
            tail = np.empty(L, dtype=np.float32) if hybrid else None
            actual = np.empty(L, dtype=np.float32)
            total = torch.zeros(width, device=device, dtype=torch.float32)
            for t in range(0, L, args.logit_chunk_size):
                end = min(t+args.logit_chunk_size, L)
                # logits at P-1+t predict answer token t.
                logp = torch.log_softmax(logits[n, P-1+t:P-1+end, :].float(), dim=-1)
                ans = torch.tensor(item['answer_ids'][t:end], device=device, dtype=torch.long)
                act = logp.gather(-1, ans[:, None]).squeeze(-1).cpu().numpy()
                if args.format == 'fixed':
                    sel = logp.index_select(-1, support_t)
                    # Direct logsumexp over complement: retains tiny tail probabilities.
                    other = torch.logsumexp(logp[:, other_mask], dim=-1, keepdim=True)
                    lp = torch.cat([sel, other], dim=-1)
                else:
                    lp = logp
                probs = lp.exp()
                # Accumulate the FULL mean on GPU before quantization/Top-K compression.
                # This is important: hybrid transfers only Top-K and one full mean.
                total += probs.sum(dim=0)
                if not torch.allclose(probs.sum(dim=-1), torch.ones(end-t, device=device), atol=5e-4, rtol=0):
                    raise ValueError('Probability mass is not 1')
                if hybrid:
                    vals, inds = torch.topk(logp, k=args.topk, dim=-1)
                    vals_np = vals.cpu().numpy()
                    storage[t:end] = vals_np
                    top_ids[t:end] = inds.cpu().numpy()
                    tail[t:end] = np.exp(log_other(vals_np))
                else:
                    save_dtype = torch.float16 if args.storage_dtype == 'float16' else torch.float32
                    storage[t:end] = lp.to(save_dtype).cpu().numpy()
                actual[t:end] = act
            record = {'mean_probs': (total/L).cpu().numpy(), 'actual_token_logprobs': actual}
            if hybrid:
                record.update(token_topk_logprobs=storage, token_topk_ids=top_ids, token_other_probs=tail)
            else:
                record['token_logprobs'] = storage
            results.append(record)
        del logits
        yield from results
    return run


def get_batches(items, batch_size, token_budget):
    batch = []
    for item in items:
        if batch and (len(batch) >= batch_size or (len(batch)+1)*max(len(item['ids']), max(len(x['ids']) for x in batch)) > token_budget):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def score(args):
    rows = load_manifest(args.manifest)
    manifest_sha = sha256(args.manifest)
    tok = get_tokenizer(args.model, args.trust_remote_code)
    tok_sha = tokenizer_fingerprint(tok)
    v = vocab_size(args.model, args.trust_remote_code)
    support_ids, support_sha = None, None
    if args.format == 'fixed':
        if not args.support:
            raise ValueError('--support is required for fixed format')
        sup = json.loads(Path(args.support).read_text())
        if sup['tokenizer_sha256'] != tok_sha or sup['vocab_size'] != v:
            raise ValueError('Tokenizer/vocabulary mismatch: fixed ID spaces cannot be compared directly')
        support_ids = np.asarray(sup['token_ids'], dtype=np.int32)
        if not len(support_ids) or len(np.unique(support_ids)) != len(support_ids) or support_ids.min() < 0 or support_ids.max() >= v:
            raise ValueError('Invalid support')
        support_sha = sha256(args.support)
    if args.format == 'full' and args.backend == 'vllm' and args.batch_size != 1:
        raise ValueError('Use --batch-size 1 for vLLM full vocabulary output')
    if args.format == 'topk' and args.backend != 'vllm':
        raise ValueError('topk currently requires vLLM')
    if args.format == 'hybrid' and args.backend != 'hf':
        raise ValueError('hybrid requires full logits in HF backend')
    if args.format in ('topk','hybrid') and not 1 <= args.topk < v:
        raise ValueError('Invalid --topk')
    # Limit is applied globally BEFORE sharding, useful for smoke tests.
    if args.limit is not None:
        rows = rows[:args.limit]
    local = rows[args.shard_index::args.num_shards]
    if args.dry_run:
        lengths = []
        truncated = 0
        for row in local:
            item = prepare(row, tok, args)
            n = len(item['answer_ids'])
            lengths.append(n)
            truncated += int(n != item['original_answer_tokens'])
        total_tokens = sum(lengths)
        print(f'Anchors={len(lengths)}, answer_tokens={total_tokens:,}, max={max(lengths, default=0)}, truncated={truncated}')
        print(f'Full per-token logprobs ({args.storage_dtype}): {total_tokens*v*np.dtype(args.storage_dtype).itemsize/1e9:.2f} GB')
        if support_ids is not None:
            print(f'Fixed per-token logprobs: {total_tokens*(len(support_ids)+1)*np.dtype(args.storage_dtype).itemsize/1e9:.2f} GB')
        return
    output = Path(args.output)
    recdir = output/'records'
    recdir.mkdir(parents=True, exist_ok=True)
    # Shared scoring config; all independent shards must use the same semantics.
    config = {'model': args.model, 'mode': args.mode, 'manifest_sha256': manifest_sha,
              'manifest': str(Path(args.manifest).resolve()), 'tokenizer_sha256': tok_sha,
              'vocab_size': v, 'format': args.format, 'support_sha256': support_sha,
              'support_ids': None if support_ids is None else support_ids.tolist(),
              'storage_dtype': args.storage_dtype, 'max_model_len': args.max_model_len,
              'max_answer_tokens': args.max_answer_tokens, 'truncate': args.truncate,
              'instruction': args.instruction, 'system_prompt': args.system_prompt,
              'dtype': args.dtype, 'backend': args.backend,
              'attn_implementation': args.attn_implementation if args.backend == 'hf' else None,
              'topk': args.topk if args.format in ('topk','hybrid') else None,
              'vllm_version': package_version('vllm') if args.backend == 'vllm' else None,
              'transformers_version': package_version('transformers'),
              'semantics': 'teacher-forced raw next-token probabilities; exclude prompt and EOS; think prefill for Qwen3'}
    # All shards must agree on actual scoring semantics. Ignore per-process batch size.
    cfgpath = output/'config.json'
    if cfgpath.exists():
        if json.loads(cfgpath.read_text()) != config:
            raise ValueError('Output directory configuration differs. Use another output directory.')
    else:
        write_json(cfgpath, config)
    if support_ids is not None:
        write_json(output/'support.json', json.loads(Path(args.support).read_text()))
    pending = [r for r in local if not (recdir/f'{r["id"]}.npz').exists()]
    print(f'Shard {args.shard_index}/{args.num_shards}: {len(local)} assigned, {len(pending)} pending', flush=True)
    if not pending:
        return
    # Prepare before loading a large model: fail explicitly on overlength/unsupported template.
    items = [prepare(r, tok, args) for r in pending]
    num_tokens = sum(len(i['answer_ids']) for i in items)
    width = v if args.format == 'full' else (len(support_ids)+1 if args.format == 'fixed' else args.topk+1)
    if args.format in ('full','fixed'):
        print(f'Pending answer tokens={num_tokens:,}; token array alone ~{num_tokens*width*np.dtype(args.storage_dtype).itemsize/1e9:.2f} GB', flush=True)
    print(f'First prompt tail: {items[0]["prompt"][-120:]!r}', flush=True)
    run = make_vllm(args, v, support_ids) if args.backend == 'vllm' else make_hf(args, v, support_ids, tok)
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(items), unit='anchor')
    except ImportError:
        bar = None
    for batch in get_batches(items, args.batch_size, args.max_batch_tokens):
        for item, arrays in zip(batch, run(batch), strict=True):
            row = item['row']
            if 'token_logprobs' in arrays:
                arrays['token_logprobs'] = arrays['token_logprobs'].astype(args.storage_dtype, copy=False)
            if 'token_topk_logprobs' in arrays:
                arrays['token_topk_logprobs'] = arrays['token_topk_logprobs'].astype(args.storage_dtype, copy=False)
            check_logprobs(arrays['actual_token_logprobs'])
            payload = {'id': np.asarray(row['id']), 'question': np.asarray(row['question']),
                       'answer': np.asarray(row['answer']), 'final_answer': np.asarray(row['final_answer']),
                       'prompt_text': np.asarray(item['prompt']),
                       'prompt_token_ids': np.asarray(item['prompt_ids'], dtype=np.int32),
                       'answer_token_ids': np.asarray(item['answer_ids'], dtype=np.int32),
                       'original_answer_tokens': np.asarray(item['original_answer_tokens'], np.int32),
                       'truncated': np.asarray(len(item['answer_ids']) != item['original_answer_tokens']), **arrays}
            dest = recdir/f'{row["id"]}.npz'
            tmp = dest.with_name(dest.name + f'.{os.getpid()}.tmp')
            with tmp.open('wb') as f:
                np.savez(f, **payload)
            os.replace(tmp, dest)
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    print(f'Finished shard {args.shard_index}', flush=True)


def merge(args):
    rows = load_manifest(args.manifest)
    output = Path(args.output)
    cfg = json.loads((output/'config.json').read_text())
    if cfg['manifest_sha256'] != sha256(args.manifest):
        raise ValueError('Manifest mismatch')
    if cfg['format'] == 'topk':
        raise ValueError('Top-k lower bounds cannot be merged as exact mean distributions')
    width = cfg['vocab_size'] if cfg['format'] in ('full','hybrid') else len(cfg['support_ids'])+1
    missing = [r['id'] for r in rows if not (output/'records'/f'{r["id"]}.npz').is_file()]
    if missing:
        raise RuntimeError(f'{len(missing)} missing records, first: {missing[:10]}')
    tmp = output/'mean_probs.tmp.npy'
    mat = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(rows), width))
    trunc = 0
    for i, row in enumerate(rows):
        with np.load(output/'records'/f'{row["id"]}.npz', allow_pickle=False) as d:
            if d['id'].item() != row['id'] or d['question'].item() != row['question'] or d['answer'].item() != row['answer']:
                raise ValueError(f'Anchor mismatch {row["id"]}')
            probs = d['mean_probs']
            if probs.shape != (width,) or not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1, atol=5e-4):
                raise ValueError(f'Invalid mean distribution {row["id"]}')
            mat[i] = probs
            trunc += int(d['truncated'])
    mat.flush()
    del mat
    os.replace(tmp, output/'mean_probs.npy')
    write_json(output/'anchor_ids.json', [r['id'] for r in rows])
    print(f'Merged ({len(rows)}, {width}) distributions; truncated={trunc}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('sample')
    p.add_argument('--data', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--n', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p = sub.add_parser('support')
    p.add_argument('--manifest', required=True)
    p.add_argument('--tokenizer', required=True, help='Model/tokenizer directory with config.json')
    p.add_argument('--size', type=int, default=1024)
    p.add_argument('--output', required=True)
    p.add_argument('--trust-remote-code', action='store_true')
    p = sub.add_parser('score')
    p.add_argument('--manifest', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--mode', choices=['think','nothink','default','raw'], default='nothink')
    p.add_argument('--backend', choices=['vllm','hf'], default='vllm')
    p.add_argument('--format', choices=['fixed','full','hybrid','topk'], default='fixed')
    p.add_argument('--support')
    p.add_argument('--topk', type=int, default=64)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-batch-tokens', type=int, default=16384)
    p.add_argument('--max-model-len', type=int, default=8192)
    p.add_argument('--max-answer-tokens', type=int, default=0, help='0: only context limit')
    p.add_argument('--truncate', action='store_true', help='Explicitly allow scoring a reference prefix')
    p.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    p.add_argument('--storage-dtype', choices=['float16','float32'], default='float16')
    p.add_argument('--gpu-memory-utilization', type=float, default=0.8)
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int)
    p.add_argument('--dry-run', action='store_true', help='Tokenize and estimate storage without loading model weights')
    p.add_argument('--system-prompt', default='')
    p.add_argument('--instruction', default='')
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--logit-chunk-size', type=int, default=128)
    p.add_argument('--attn-implementation', default='sdpa')
    p.add_argument('--max-vllm-full-elements', type=int, default=20_000_000)
    p = sub.add_parser('merge')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    for name in ('n','size','topk','batch_size','max_batch_tokens','max_model_len','tp','num_shards','logit_chunk_size'):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.cmd == 'score':
        if not 0 <= args.shard_index < args.num_shards or (args.limit is not None and args.limit < 1):
            parser.error('Invalid shard or limit')
    handlers = {
        "sample": sample,
        "support": support,
        "score": score,
        "merge": merge,
    }
    handlers[args.cmd](args)


if __name__ == '__main__':
    main()
