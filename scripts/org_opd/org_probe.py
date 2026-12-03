#!/usr/bin/env python3
"""Fixed-prefix ORG-OPD diagnostic (Qwen3, shared tokenizer, raw T=1 scores).
No optimizer, no model backward. Run prepare -> score -> analyze in separate processes.
The OPD gradient is an on-policy logit-level surrogate, not a full FSDP update.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def prepare(a):
    import pandas as pd
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.student, trust_remote_code=True)
    df = pd.read_parquet(a.data)
    if 'prompt' not in df.columns:
        raise ValueError('Expected parquet prompt column containing chat messages; adapt explicitly for other schemas.')
    rng = np.random.default_rng(a.seed)
    items, seen = [], set()
    for i in rng.permutation(len(df)):
        row = df.iloc[int(i)]
        messages = [dict(x) for x in list(row['prompt'])]
        ids = list(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
        if not ids or len(ids) > a.max_prompt or tuple(ids) in seen:
            continue
        seen.add(tuple(ids))
        q = '\n'.join(str(m['content']) for m in messages if m['role'] == 'user')
        items.append(dict(question_id=int(i), question=q, prompt_ids=ids))
        if len(items) >= a.questions:
            break
    if not items:
        raise RuntimeError('No valid unique prompts')
    eos = set()
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    try:
        e = GenerationConfig.from_pretrained(a.student).eos_token_id
        if isinstance(e, int):
            eos.add(e)
        elif e:
            eos.update(e)
    except OSError:
        pass
    llm = LLM(model=a.student, tensor_parallel_size=1, trust_remote_code=True,
              max_model_len=a.max_prompt+a.max_new, gpu_memory_utilization=a.gpu_memory_utilization, seed=a.seed)
    params = SamplingParams(n=1, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new,
                            stop_token_ids=sorted(eos) or None, seed=a.seed)
    outputs = llm.generate([{'prompt_token_ids': x['prompt_ids']} for x in items], params, use_tqdm=True)
    if len(outputs) != len(items):
        raise RuntimeError('Generation output count mismatch')
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total, count, truncated = 0, 0, 0
    with dest.open('w', encoding='utf-8') as f:
        for item, out in zip(items, outputs):
            if list(out.prompt_token_ids) != item['prompt_ids']:
                raise ValueError('vLLM prompt token IDs mismatch')
            y = list(out.outputs[0].token_ids)
            finish = out.outputs[0].finish_reason
            if y and y[-1] in eos:
                y.pop()
            if not y:
                continue
            pos = sorted(rng.choice(len(y), min(a.tokens_per_question, len(y)), replace=False).tolist())
            item.update(response_ids=y, positions=pos, finish_reason=finish, rollout_model=str(Path(a.student).resolve()))
            f.write(json.dumps(item, ensure_ascii=False)+'\n')
            total += len(pos); count += 1; truncated += finish == 'length'
    if not count:
        raise RuntimeError('All rollouts empty')
    print(json.dumps(dict(questions=count, sampled_states=total, length_stopped=truncated, path=str(dest)), indent=2))
    # Label these manually using the questions; do not use test set to tune.
    import csv
    topics = dest.with_suffix('.topics.csv')
    if not topics.exists():
        with topics.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['question_id','topic','question'])
            w.writeheader()
            for r in read_jsonl(dest):
                w.writerow(dict(question_id=r['question_id'], topic='', question=r['question']))
    print('Optional topic annotation:', topics)


def grad_proxy(zs, zt, action, loga, tau, topk):
    """Exactly differentiate one on-policy, unclipped k1 policy surrogate at ratio=1.
    Top-K only_stu/student_p when topk>0; sampled action k1 when topk=0.
    Same sampled states and sum reduction for both losses. No model backward.
    """
    import torch
    import torch.nn.functional as F
    z = zs.detach().float().requires_grad_(True)
    sl = F.log_softmax(z, -1)
    tl = F.log_softmax(zt.detach().float(), -1)
    p, pt = sl.exp(), tl.exp()
    if topk:
        ids = sl.detach().topk(topk, dim=-1).indices
    else:
        ids = action[:, None]
    new = sl.gather(-1, ids)
    old = new.detach()
    tch = tl.gather(-1, ids)
    with torch.no_grad():
        adv = -(old-tch)
        if topk:
            adv = adv * old.softmax(-1)
    pg = -(adv * (new-old).exp()).sum()
    ss, ts = p @ loga.T, pt @ loga.T
    rs, rt = F.log_softmax(ss/tau, -1), F.log_softmax(ts/tau, -1)
    org_per = (rt.exp()*(rt-rs)).sum(-1)
    go, = torch.autograd.grad(pg, z, retain_graph=True)
    gr, = torch.autograd.grad(org_per.sum(), z)
    with torch.no_grad():
        data = dict(
            score_s=ss, score_t=ts,
            top_s=sl.argmax(-1), top_t=tl.argmax(-1),
            entropy_s=-(p*sl).sum(-1), entropy_t=-(pt*tl).sum(-1),
            local_kl=(p*(sl-tl)).sum(-1).clamp_min(0), org_kl=org_per,
            g_opd2=go.square().sum(-1), g_org2=gr.square().sum(-1),
            g_dot=(go*gr).sum(-1),
            onehot_score=loga[:, tl.argmax(-1)].T,
        )
    return {k:v.detach() for k,v in data.items()}


def score(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from verl.utils.org_opd import make_org_cfg, _log_anchors
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    bank_path = Path(a.bank).resolve()
    meta = json.loads((bank_path.parent/'config.json').read_text())
    teacher = a.teacher or meta['model']
    cfg = make_org_cfg(path=str(bank_path), teacher=teacher, student=a.student, mode='nothink', step=a.anchor_step,
                       count=a.anchors, seed=a.anchor_seed, weight=a.weight, tau=a.tau, chunk_size=a.chunk,
                       teacher_temperature=1., student_temperature=1.)
    loga = _log_anchors(cfg['anchor_path'], tuple(cfg['anchor_rows']), cfg['eps'], device)
    print('Anchor IDs (row numbers):', cfg['anchor_rows'], flush=True)
    # Same fixed permutation for all anchors, applied to neither model; breaks token semantics.
    perm = torch.from_numpy(np.random.default_rng(a.seed+1).permutation(loga.shape[-1])).to(device=device, dtype=torch.long)
    null_a = loga.index_select(1, perm)
    items = read_jsonl(a.probe)
    if not items:
        raise RuntimeError('Empty probe')
    same_rollout_model = all(r.get('rollout_model') == str(Path(a.student).resolve()) for r in items)
    if not same_rollout_model:
        print('WARNING: scoring a model different from rollout generator; gradient is a fixed-state proxy, not a strictly on-policy sample.', flush=True)
    def load(path):
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True).eval().to(device)
        if model.config.model_type != 'qwen3':
            raise ValueError('This scoring path assumes standard Qwen3 LM head; adapt for other architectures.')
        return model
    tmodel = load(teacher); smodel = load(a.student)
    @torch.no_grad()
    def selected_logits(model, ids, positions):
        h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        # Causal shift: hidden at P-1+t predicts response token t.
        z = model.get_output_embeddings()(h[0].index_select(0, positions)).float()
        if z.shape[-1] != loga.shape[-1]:
            raise ValueError('LM head vocabulary does not match offline anchor bank')
        return z
    store = {}
    for i, row in enumerate(items):
        p, y = row['prompt_ids'], row['response_ids']
        pos = np.asarray(row['positions'], dtype=np.int64)
        if not len(p) or not len(pos) or pos.min() < 0 or pos.max() >= len(y):
            raise ValueError('Invalid saved positions')
        ids = torch.tensor([p+y], dtype=torch.long, device=device)
        hpos = torch.as_tensor(len(p)-1+pos, dtype=torch.long, device=device)
        actions = torch.as_tensor(np.asarray(y)[pos], dtype=torch.long, device=device)
        zt, zs = selected_logits(tmodel, ids, hpos), selected_logits(smodel, ids, hpos)
        for start in range(0, len(pos), a.chunk):
            end = min(start+a.chunk, len(pos)); slc = slice(start,end)
            d = grad_proxy(zs[slc], zt[slc], actions[slc], loga, a.tau, a.top_k)
            with torch.no_grad():
                d['null_t'] = F.softmax(zt[slc], -1) @ null_a.T
                d['null_s'] = F.softmax(zs[slc], -1) @ null_a.T
            d = {k:v.cpu().numpy() for k,v in d.items()}
            d.update(question_id=np.full(end-start, row['question_id'], dtype=np.int64), position=pos[slc], action=actions[slc].cpu().numpy())
            for k,v in d.items():
                store.setdefault(k, []).append(v)
        if (i+1)%8 == 0 or i+1 == len(items):
            print(f'Scored {i+1}/{len(items)} questions', flush=True)
    arrays = {k:np.concatenate(v, axis=0) for k,v in store.items()}
    for k,v in arrays.items():
        if not np.isfinite(v).all():
            raise ValueError('Non-finite diagnostic values: '+k)
    arrays['anchor_rows'] = np.array(cfg['anchor_rows'])
    dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **arrays)
    dest.with_suffix('.config.json').write_text(json.dumps(dict(student=a.student, teacher=teacher, bank=str(bank_path),
        same_rollout_model=same_rollout_model, top_k=a.top_k, weight=a.weight, tau=a.tau, anchor_rows=cfg['anchor_rows'],
        anchor_seed=a.anchor_seed, anchor_step=a.anchor_step), indent=2), encoding='utf-8')
    print('Saved:', dest)


def ranks(x):
    from scipy.stats import rankdata
    r = rankdata(-x, method='average', axis=-1).astype(np.float64)
    r -= r.mean(-1, keepdims=True)
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.divide(r, n, out=np.full_like(r, np.nan), where=n>0)


def stat(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, mean=None, median=None)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)))


def spearman(x,y):
    from scipy.stats import spearmanr
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return None
    result = float(spearmanr(x,y).statistic)
    return result if math.isfinite(result) else None


def analyze(a):
    import pandas as pd
    d = dict(np.load(a.scores, allow_pickle=False))
    qt, h, token = d['question_id'], d['entropy_t'], d['top_t']
    ut, us, u1 = map(ranks, (d['score_t'],d['score_s'],d['onehot_score']))
    unt, uns = map(ranks, (d['null_t'],d['null_s']))
    rho = np.sum(ut*us, -1)
    r_one = np.sum(ut*u1, -1)
    dist = np.clip((1-rho)/2, 0, 1)
    good = np.isfinite(ut).all(-1)
    rng = np.random.default_rng(a.seed)
    groups = {k:[] for k in ['B_same_top1_diff_question','C_diff_top1_diff_question','D_same_question_diff_state_same_top1','B_null','C_null']}
    # B and C use identical query states and similar teacher entropy. One random partner per group/query.
    for i in range(len(qt)):
        if not good[i]: continue
        ent = (np.abs(h-h[i]) <= a.entropy_tol) & good
        cross = ent & (qt!=qt[i]); same = token==token[i]
        b, c = np.flatnonzero(cross & same), np.flatnonzero(cross & ~same)
        if len(b) and len(c):
            j, k = rng.choice(b), rng.choice(c)
            groups['B_same_top1_diff_question'].append(ut[i]@ut[j]); groups['C_diff_top1_diff_question'].append(ut[i]@ut[k])
            groups['B_null'].append(unt[i]@unt[j]); groups['C_null'].append(unt[i]@unt[k])
        z = np.flatnonzero(ent & (qt==qt[i]) & same & (np.arange(len(qt))!=i))
        if len(z): groups['D_same_question_diff_state_same_top1'].append(ut[i]@ut[rng.choice(z)])
    result = dict(n_states=int(len(qt)), n_questions=int(len(np.unique(qt))), anchor_count=int(ut.shape[-1]),
                  same_state_TS=stat(rho), teacher_vs_onehot=stat(r_one), null_same_state_TS=stat(np.sum(unt*uns,-1)),
                  matched_pairs={k:stat(v) for k,v in groups.items()})
    # Optional topic labels: compare matched pairs on same top1 and similar entropy.
    if a.topics:
        topics = pd.read_csv(a.topics).dropna(subset=['topic'])
        mapping = {int(r.question_id): str(r.topic).strip() for r in topics.itertuples() if str(r.topic).strip()}
        cats = np.array([mapping.get(int(x),'') for x in qt])
        s,diff,s0,d0 = [],[],[],[]
        for i in range(len(qt)):
            if not good[i] or not cats[i]: continue
            mask = good & (np.abs(h-h[i])<=a.entropy_tol) & (qt!=qt[i]) & (token==token[i]) & (cats!='')
            j,k = np.flatnonzero(mask & (cats==cats[i])), np.flatnonzero(mask & (cats!=cats[i]))
            if len(j) and len(k):
                j,k = rng.choice(j),rng.choice(k)
                s.append(ut[i]@ut[j]); diff.append(ut[i]@ut[k]); s0.append(unt[i]@unt[j]); d0.append(unt[i]@unt[k])
        result['topic_control'] = dict(same_topic=stat(s), different_topic=stat(diff), paired_delta=stat(np.asarray(s)-np.asarray(diff)),
                                        null_same_topic=stat(s0), null_different_topic=stat(d0))
    result['onehot_by_entropy'] = {f'{lo:g}_to_{hi:g}':stat(r_one[(h>=lo)&(h<hi)]) for lo,hi in [(0,.1),(.1,.5),(.5,1.),(1.,float('inf'))]}
    ok = np.isfinite(dist)
    result['rank_distance_quantiles'] = {str(q):float(np.quantile(dist[ok],q)) for q in [.5,.8,.95]} if ok.any() else {}
    result['rank_distance_vs_local_kl_spearman'] = spearman(dist[ok],d['local_kl'][ok])
    go, gr, dot = [np.asarray(d[k],dtype=np.float64) for k in ['g_opd2','g_org2','g_dot']]
    norm_o, norm_r = np.sqrt(go.sum()),np.sqrt(gr.sum())
    valid = (go>1e-20)&(gr>1e-20)
    c = np.full(len(go), np.nan); c[valid] = dot[valid]/np.sqrt(go[valid]*gr[valid])
    ratio = np.full(len(go), np.nan); nz=go>1e-20; ratio[nz]=a.weight*np.sqrt(gr[nz]/go[nz])
    result['gradient_proxy'] = dict(weight=a.weight, unweighted_ratio=float(norm_r/norm_o) if norm_o else None,
        weighted_ratio=float(a.weight*norm_r/norm_o) if norm_o else None,
        global_cosine=float(dot.sum()/(norm_o*norm_r)) if norm_o and norm_r else None,
        negative_cosine_fraction=float((c[valid]<0).mean()) if valid.any() else None, per_token_weighted_ratio=stat(ratio))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    df = pd.DataFrame(dict(question_id=qt,position=d['position'],action=d['action'],teacher_top1=token,student_top1=d['top_s'],
        teacher_entropy=h,student_entropy=d['entropy_s'],local_kl=d['local_kl'],org_kl=d['org_kl'],rho_TS=rho,rank_distance=dist,
        onehot_rho=r_one,gradient_ratio=ratio,gradient_cosine=c))
    top = np.argsort(-d['score_t'],axis=-1)[:,:min(5,ut.shape[-1])]
    df['teacher_top5_anchor_rows'] = [';'.join(map(str,v)) for v in d['anchor_rows'][top]]
    df.to_csv(out.with_suffix('.tokens.csv'),index=False)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


def selftest():
    import torch
    torch.manual_seed(5)
    z,t=torch.randn(5,13),torch.randn(5,13)
    a=torch.randn(7,13).log_softmax(-1)
    for k in [0,4]:
        y=torch.randint(0,13,(5,))
        g=grad_proxy(z,t,y,a,.5,k)
        p=z.softmax(-1); sl=z.log_softmax(-1); tl=t.log_softmax(-1)
        ids=sl.topk(k,-1).indices if k else y[:,None]
        delta=sl.gather(-1,ids)-tl.gather(-1,ids)
        adv=-delta*(sl.gather(-1,ids).softmax(-1) if k else 1.)
        exp=p*adv.sum(-1,keepdim=True);exp.scatter_add_(-1,ids,-adv)
        assert torch.allclose(g['g_opd2'],exp.square().sum(-1),atol=1e-6)
        d=grad_proxy(z,z,y,a,.5,k)
        assert d['g_org2'].max()<1e-10 and d['g_opd2'].max()<1e-10
    x=np.array([[3.,2.,1.],[1.,2.,3.],[1.,1.,1.]])
    u=ranks(x)
    assert np.isclose(u[0]@u[1],-1) and np.isnan(u[2]).all()
    print('PASS: sampled/top-K gradient proxy, identical distributions, Spearman direction and ties.')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare');q.add_argument('--student',required=True);q.add_argument('--data',required=True);q.add_argument('--out',required=True)
    q.add_argument('--questions',type=int,default=64);q.add_argument('--tokens-per-question',type=int,default=32);q.add_argument('--max-prompt',type=int,default=1024);q.add_argument('--max-new',type=int,default=2048);q.add_argument('--temperature',type=float,default=1.);q.add_argument('--top-p',type=float,default=1.);q.add_argument('--seed',type=int,default=42);q.add_argument('--gpu-memory-utilization',type=float,default=.75);q.set_defaults(fn=prepare)
    q=sub.add_parser('score');q.add_argument('--probe',required=True);q.add_argument('--student',required=True);q.add_argument('--teacher');q.add_argument('--bank',required=True);q.add_argument('--out',required=True);q.add_argument('--anchors',type=int,required=True);q.add_argument('--tau',type=float,required=True);q.add_argument('--top-k',type=int,required=True);q.add_argument('--anchor-seed',type=int,default=42);q.add_argument('--anchor-step',type=int,default=0);q.add_argument('--seed',type=int,default=42);q.add_argument('--weight',type=float,default=.1);q.add_argument('--chunk',type=int,default=32);q.add_argument('--device',default='cuda:0');q.set_defaults(fn=score)
    q=sub.add_parser('analyze');q.add_argument('--scores',required=True);q.add_argument('--out',required=True);q.add_argument('--topics');q.add_argument('--entropy-tol',type=float,default=.1);q.add_argument('--seed',type=int,default=42);q.add_argument('--weight',type=float,default=.1);q.set_defaults(fn=analyze)
    q=sub.add_parser('selftest');q.set_defaults(fn=lambda _: selftest())
    args=p.parse_args();args.fn(args)

if __name__=='__main__': main()
