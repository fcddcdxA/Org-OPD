#!/usr/bin/env python3
"""CPU unit tests; not a Ray or GPU integration test."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch

try:
    from verl.utils import org_opd as org
except (ImportError, ModuleNotFoundError):
    import org_opd as org


def main():
    torch.manual_seed(17)
    B, L, R, V, K = 2, 7, 3, 11, 4
    attention = torch.tensor([[0,0,1,1,1,1,1], [0,1,1,1,1,1,0]])
    mask = torch.tensor([[1,1,1],[1,1,0]])
    idx = attention.flatten().nonzero().flatten()
    base = torch.randn(B,L,V)
    x = base.reshape(-1,V)[idx].clone().requires_grad_()
    a = torch.rand(12,V); a[0,0]=0; a /= a.sum(-1,keepdim=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'mean_probs.npy'
        np.save(p,a.numpy())
        (p.parent/'config.json').write_text(json.dumps({'format':'hybrid','vocab_size':V}))
        (p.parent/'anchor_ids.json').write_text(json.dumps([str(i) for i in range(12)]))
        # Isolate driver sampling from real tokenizer/model I/O for this CPU test.
        original = org.validate_bank
        org.validate_bank=lambda *args:(len(a),(9,))
        try:
            cfg=org.make_org_cfg(str(p),'T','S','nothink',step=1,count=K,seed=42,tau=.4,chunk_size=2)
            same=org.make_org_cfg(str(p),'T','S','nothink',step=1,count=K,seed=42,tau=.4,chunk_size=2)
            other=org.make_org_cfg(str(p),'T','S','nothink',step=2,count=K,seed=42,tau=.4,chunk_size=2)
            assert cfg['anchor_rows']==same['anchor_rows'] and cfg['anchor_rows']!=other['anchor_rows']
            assert len(set(cfg['anchor_rows']))==K
        finally:
            org.validate_bank=original
        # Only the terminal EOS is excluded; the original mask is unchanged.
        resp=torch.tensor([[9,2,9],[3,4,9]])
        rel_mask=org.org_response_mask(mask,resp,cfg)
        assert rel_mask.tolist()==[[True,True,False],[True,True,False]]
        assert mask.tolist()==[[1,1,1],[1,1,0]]
        s = org.student_relation_from_packed_logits(x,mask,idx,L,cfg)
        t = org.teacher_relation_from_packed_logits(x.detach(),mask,idx,L,cfg)
        sel=a[cfg['anchor_rows']].clamp_min(cfg['eps']);sel/=sel.sum(-1,keepdim=True)
        loga=sel.log()
        # Per-token exact relation [B, R, K]; only valid response positions matter.
        dense=base[:, -R-1:-1].softmax(-1)
        exact=((dense@loga.T)/cfg['tau']).log_softmax(-1)
        valid=mask.bool()
        assert torch.allclose(s[valid],exact[valid],atol=1e-5) and torch.allclose(t[valid],exact[valid],atol=1e-5)
        assert abs(org.org_loss(s,t,mask)[0].item()) < 1e-6
        target = org.teacher_relation_from_packed_logits(x.detach()*1.6+torch.randn_like(x)*.3,mask,idx,L,cfg)
        loss,_=org.org_loss(s,target,mask); loss.backward()
        assert loss>0 and x.grad.abs().sum()>0 and torch.isfinite(x.grad).all()
        # Reference gradient: autograd through the same per-token forward.
        y=x.detach().clone().requires_grad_()
        pos,dst=org._token_positions(mask,idx,L)
        ref_scores=torch.zeros(B*R,K).index_copy(0,dst,(y[pos].float().softmax(-1)@loga.T))
        ref_logr=(ref_scores.view(B,R,K)/cfg['tau']).log_softmax(-1)
        ref_loss,_=org.org_loss(ref_logr,target,mask); ref_loss.backward()
        assert torch.allclose(x.grad,y.grad,atol=2e-6,rtol=1e-4)
        unused=torch.ones(idx.numel(),dtype=torch.bool);unused[pos]=False
        assert (x.grad[unused]==0).all()
        diag=org.student_relation_from_packed_logits(x,mask,idx,L,{**cfg,'weight':0})
        assert not diag.requires_grad
        print('PASS: memory-mapped bank, deterministic sampling, per-token full KL, packed mask, teacher detach, custom gradient and weight=0')
        print(f'loss={loss.item():.6f}, gradient_norm={x.grad.norm().item():.6f}')

if __name__=='__main__':
    main()
