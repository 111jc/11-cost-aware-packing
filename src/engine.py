"""Real OpenCL device training for a tied single-head character LM."""
import os
import time
import numpy as np
import pyopencl as cl
from corpus import CAP, V, ROOT

D = 16
FI, OI, BI = V*D, V*D+D*D, V*D+D*D+D*V
P = BI+V
def initial(seed):
    r = np.random.default_rng(seed)
    return np.concatenate([r.normal(0,.15,FI), r.normal(0,1/np.sqrt(D),D*D),
                           r.normal(0,.20,D*V), np.zeros(V)]).astype("f")
def positions():
    p = np.arange(CAP)[:,None]
    d = np.arange(D)[None,:]
    z = p / 10000.**(2*(d//2)/D)
    return (.08*np.where(d%2,np.cos(z),np.sin(z))).astype("f")

def layout(seqs, pad=False):
    row_width = max(map(len, seqs))
    meta = []
    for seq in seqs:
        start = len(meta)
        n = len(seq)
        end = start + (row_width if pad else n)
        for j in range(end-start):
            x = seq[j] if j < n else 0
            y = seq[j+1] if j+1 < n else -1
            meta.append((x, y, j, start, end))
    if not 0 < len(meta) <= CAP:
        raise ValueError("Physical slots exceed pack capacity")
    return np.asarray(meta, dtype=np.int32)

class GPU:
    def __init__(self):
        tic = time.perf_counter()
        devices = [d for p in cl.get_platforms() for d in p.get_devices()
                   if d.type & cl.device_type.GPU]
        selector = os.getenv("PACKING_DEVICE", "")
        self.device = next(d for d in devices if selector.lower() in
                           (d.name+" "+d.platform.name).lower())
        ctx = cl.Context([self.device])
        self.q = cl.CommandQueue(ctx)
        program = cl.Program(ctx, (ROOT/"src/model.cl").read_text()).build(
            options=[f"-DD={D}", f"-DV={V}", f"-DCAP={CAP}"])
        names = "embed attention hidden project cross_entropy back_hidden back_context back_score back_input weights_grad"
        self.k = {name: cl.Kernel(program, name) for name in names.split()}
        sizes = dict(m=CAP*5, w=P, pos=CAP*D, x=CAP*D, p=CAP**2, ctx=CAP*D, h=CAP*D,
                     z=CAP*V, dz=CAP*V, loss=CAP, dh=CAP*D, dc=CAP*D, ds=CAP**2, dx=CAP*D, grad=P)
        self.b = {k: cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=4*s) for k,s in sizes.items()}
        self.buffer_bytes = 4*sum(sizes.values())
        cl.enqueue_copy(self.q,self.b["pos"],positions(),is_blocking=True)
        self.startup_s = time.perf_counter()-tic
    def upload(self, weights):
        cl.enqueue_copy(self.q, self.b["w"], np.ascontiguousarray(weights,dtype="f"), is_blocking=True)
    def run(self, m, train=True, logits=False):
        n = len(m)
        b, q = self.b, self.q
        cl.enqueue_copy(q,b["m"],m,is_blocking=False)
        def call(k, shape, names):
            self.k[k](q,shape,None,*(b[s] for s in names.split()))
        call("embed",(n,D),"m w pos x")
        call("attention",(n,),"m x p ctx")
        call("hidden",(n,D),"ctx w h")
        call("project",(n,V),"h w z")
        call("cross_entropy",(n,),"m z dz loss")
        grad = None
        if train:
            call("back_hidden",(n,D),"dz w h dh")
            call("back_context",(n,D),"dh w dc")
            call("back_score",(n,),"m p x ctx dc ds")
            call("back_input",(n,D),"m x dc p ds dx")
            self.k["weights_grad"](q,(P,),None,np.int32(n),
                                   *(b[s] for s in "m dx ctx dh h dz grad".split()))
            grad = np.empty(P,"f")
            cl.enqueue_copy(q,grad,b["grad"],is_blocking=False)
        z = None
        if logits:
            z = np.empty((n,V),"f")
            cl.enqueue_copy(q,z,b["z"],is_blocking=False)
        losses = np.empty(n,"f")
        cl.enqueue_copy(q,losses,b["loss"],is_blocking=True)
        return losses, grad, z

class Adam:
    def __init__(self, seed):
        self.w = initial(seed)
        self.m = np.zeros(P)
        self.v = np.zeros(P)
        self.t = 0
    def update(self, grad, lr=.014):
        self.t += 1
        self.m = .9*self.m+.1*grad
        self.v = .999*self.v+.001*grad*grad
        self.w -= lr*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
