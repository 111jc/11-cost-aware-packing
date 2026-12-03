"""Independent float64 reference, numerical derivative, and plan/boundary tests."""
from itertools import product
import numpy as np
from corpus import CAP, V
from engine import GPU, D, FI, OI, BI, layout, initial, positions
from plans import METHODS, schedule

def reference(w, s):
    e, f, o, bias = w[:FI].reshape(V,D), w[FI:OI].reshape(D,D), w[OI:BI].reshape(D,V), w[BI:]
    x = e[np.asarray(s)] + positions()[:len(s)]
    score = x @ x.T / np.sqrt(D)
    score[np.triu_indices(len(s),1)] = -np.inf
    a = np.exp(score - score.max(axis=1,keepdims=True))
    a /= a.sum(axis=1,keepdims=True)
    z = np.tanh((x + a@x)@f)@o + bias
    row = z[:-1]
    mx = row.max(axis=1, initial=-np.inf) if len(row) else np.array([])
    losses = np.log(np.exp(row-mx[:,None]).sum(axis=1))+mx-row[np.arange(len(row)),s[1:]]
    return z, losses.sum()

def check(g):
    w = initial(193)
    g.upload(w)
    seqs = [[1],[5,5,2,43],[7,9],[18,2,1,5,3,4]]
    dense = w.astype("d")
    packed_grad_errors, logit_errors, fd_errors, component_errors = [], [], [], []
    for pad in (False,True):
        m = layout(seqs,pad)
        losses, joint, z = g.run(m,logits=True)
        separate = np.zeros_like(joint)
        offset = 0
        for s in seqs:
            sm = layout([s])
            single, grad, logits = g.run(sm,logits=True)
            rz, loss64 = reference(dense,s)
            assert np.allclose(z[offset:offset+len(s)],rz,atol=3e-6)
            logit_errors.append(float(np.max(abs(z[offset:offset+len(s)]-rz))))
            # Isolate this document's own contribution while it is inside the pack.
            mi=m.copy()
            mi[:offset,1]=-1
            mi[offset+len(s):,1]=-1
            _, isolated, _=g.run(mi)
            component_errors.append(float(np.max(abs(grad-isolated))))
            assert abs(single.sum(dtype="d")-loss64)<3e-5
            separate+=grad
            assert list(m[offset:offset+len(s),2])==list(range(len(s)))
            assert m[offset+len(s)-1,1]==-1
            offset+=max(map(len,seqs)) if pad else len(s)
        packed_grad_errors.append(float(np.max(abs(separate-joint))))
        assert (m[:,1]>=0).sum()==sum(len(s)-1 for s in seqs)
        assert abs(losses.sum(dtype="d")-sum(reference(dense,s)[1] for s in seqs))<4e-5
        assert np.allclose(separate,joint,atol=4e-6)
        all_dirs=np.random.default_rng(891)
        for _ in range(8):
            d=all_dirs.normal(size=len(w)); d/=np.linalg.norm(d)
            ep=1e-4
            numerical=sum(reference(dense+ep*d,s)[1]-reference(dense-ep*d,s)[1] for s in seqs)/(2*ep)
            fd_errors.append(float(abs(np.dot(joint,d)-numerical)))
        edited=[list(s) for s in seqs]; edited[1]=[22]*len(edited[1])
        changed=g.run(layout(edited,pad),logits=True)[2]
        first=m[:,3]==m[0,3]; last=m[:,3]>=m[-len(seqs[-1]),3]
        assert np.array_equal(z[first|last],changed[first|last])
        # Changing the last character cannot modify earlier logits of the same sequence.
        edited=[list(s) for s in seqs]; edited[-1][-1]=40
        causal=g.run(layout(edited,pad),logits=True)[2]
        assert np.array_equal(z[:-1],causal[:-1])
    assert max(fd_errors)<3e-6 and max(component_errors)<3e-6
    cases=0
    for method in METHODS:
        for ranks in (1,2,4):
            for n in range(5):
                for ls in product((1,2,3,4),repeat=n):
                    schedule(method,ls,4,ranks,(1,.3,1)); cases+=1
        try:
            schedule(method,[5],4,2,(1,1,1))
        except ValueError:
            pass
        else:
            raise AssertionError("Oversize sequence was accepted")
    # A witness with equal token sums and unequal quadratic work.
    witness=[[8,2,2],[4,4,4]]
    assert [sum(q) for q in witness]==[12,12]
    assert [sum(n*n for n in q) for q in witness]==[72,48]
    return dict(plan_cases=cases, max_reference_logit_error=max(logit_errors),
                max_packed_sum_gradient_error=max(packed_grad_errors), max_isolated_gradient_error=max(component_errors),
                max_directional_error=max(fd_errors), equal_tokens_witness=witness,
                checks="positions, final labels, pads, causal and cross-segment perturbations, token denominator, all parameters")
