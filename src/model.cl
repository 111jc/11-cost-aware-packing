// D, V, CAP supplied by the host. Q=K=V=x; each query visits its own causal segment.
#define FI (V*D)
#define OI (FI+D*D)
#define BI (OI+D*V)
__kernel void embed(__global const int *m, __global const float *w,
                    __global const float *pos, __global float *x) {
    int t=get_global_id(0), d=get_global_id(1);
    x[t*D+d]=w[m[5*t]*D+d]+pos[m[5*t+2]*D+d];
}
__kernel void attention(__global const int *m, __global const float *x,
                        __global float *p, __global float *ctx) {
    int t=get_global_id(0), start=m[5*t+3];
    float mx=-INFINITY, denom=0.f;
    for (int k=start;k<=t;k++) {
        float s=0.f;
        for (int d=0;d<D;d++) s+=x[t*D+d]*x[k*D+d];
        s*=rsqrt((float)D);
        p[t*CAP+k-start]=s;
        mx=fmax(mx,s);
    }
    for (int k=start;k<=t;k++) {
        float a=exp(p[t*CAP+k-start]-mx);
        p[t*CAP+k-start]=a;
        denom+=a;
    }
    float acc[D]={0};
    for (int k=start;k<=t;k++) {
        float a=p[t*CAP+k-start]/denom;
        p[t*CAP+k-start]=a;
        for (int d=0;d<D;d++) acc[d]+=a*x[k*D+d];
    }
    for (int d=0;d<D;d++) ctx[t*D+d]=x[t*D+d]+acc[d];
}
__kernel void hidden(__global const float *ctx, __global const float *w, __global float *h) {
    int t=get_global_id(0), j=get_global_id(1);
    float v=0.f;
    for (int d=0;d<D;d++) v+=ctx[t*D+d]*w[FI+d*D+j];
    h[t*D+j]=tanh(v);
}
__kernel void project(__global const float *h, __global const float *w, __global float *z) {
    int t=get_global_id(0), v=get_global_id(1);
    float s=w[BI+v];
    for (int j=0;j<D;j++) s+=h[t*D+j]*w[OI+j*V+v];
    z[t*V+v]=s;
}
__kernel void cross_entropy(__global const int *m, __global const float *z,
                            __global float *dz, __global float *loss) {
    int t=get_global_id(0), y=m[5*t+1];
    float mx=-INFINITY, sum=0.f;
    for (int v=0;v<V;v++) mx=fmax(mx,z[t*V+v]);
    for (int v=0;v<V;v++) { float e=exp(z[t*V+v]-mx); dz[t*V+v]=e; sum+=e; }
    loss[t]=y<0 ? 0.f : log(sum)+mx-z[t*V+y];
    for (int v=0;v<V;v++) dz[t*V+v]=y<0 ? 0.f : dz[t*V+v]/sum-(v==y);
}
__kernel void back_hidden(__global const float *dz, __global const float *w,
                          __global const float *h, __global float *dh) {
    int t=get_global_id(0), j=get_global_id(1);
    float s=0.f;
    for (int v=0;v<V;v++) s+=dz[t*V+v]*w[OI+j*V+v];
    float val=h[t*D+j];
    dh[t*D+j]=s*(1.f-val*val);
}
__kernel void back_context(__global const float *dh, __global const float *w, __global float *dc) {
    int t=get_global_id(0), d=get_global_id(1);
    float s=0.f;
    for (int j=0;j<D;j++) s+=dh[t*D+j]*w[FI+d*D+j];
    dc[t*D+d]=s;
}
__kernel void back_score(__global const int *m, __global const float *p,
                         __global const float *x, __global const float *ctx,
                         __global const float *dc, __global float *ds) {
    int t=get_global_id(0), start=m[5*t+3];
    for (int k=start;k<=t;k++) {
        float s=0.f;
        for (int d=0;d<D;d++)
            s+=dc[t*D+d]*(x[k*D+d]-ctx[t*D+d]+x[t*D+d]);
        ds[t*CAP+k-start]=p[t*CAP+k-start]*s*rsqrt((float)D);
    }
}
__kernel void back_input(__global const int *m, __global const float *x, __global const float *dc,
                         __global const float *p, __global const float *ds, __global float *dx) {
    int t=get_global_id(0), d=get_global_id(1), start=m[5*t+3], end=m[5*t+4];
    float s=dc[t*D+d];
    for (int k=start;k<=t;k++) s+=ds[t*CAP+k-start]*x[k*D+d];
    for (int q=t;q<end;q++)
        s+=ds[q*CAP+t-start]*x[q*D+d]+p[q*CAP+t-start]*dc[q*D+d];
    dx[t*D+d]=s;
}
__kernel void weights_grad(int n, __global const int *m, __global const float *dx,
        __global const float *ctx, __global const float *dh, __global const float *h,
        __global const float *dz, __global float *grad) {
    int i=get_global_id(0);
    float s=0.f;
    if (i<FI) {
        for (int t=0;t<n;t++) if (m[t*5]==i/D) s+=dx[t*D+i%D];
    } else if (i<OI) {
        int u=i-FI;
        for (int t=0;t<n;t++) s+=ctx[t*D+u/D]*dh[t*D+u%D];
    } else if (i<BI) {
        int u=i-OI;
        for (int t=0;t<n;t++) s+=h[t*D+u/V]*dz[t*V+u%V];
    } else {
        for (int t=0;t<n;t++) s+=dz[t*V+i-BI];
    }
    grad[i]=s;
}
