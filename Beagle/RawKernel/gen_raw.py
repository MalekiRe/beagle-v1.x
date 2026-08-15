
# gen_raw.py - generates beagle_raw.ptx
import pathlib
OUTDIR = pathlib.Path('/home/malek/beagle-work/beagle-v1.x/Beagle/RawKernel')

class G:
    def __init__(self):
        self.L = []
        self.rc = 0; self.fc = 0; self.pc = 0; self.dc = 0
    def r(self): r = f'%r{self.rc}'; self.rc += 1; return r
    def f(self): r = f'%f{self.fc}'; self.fc += 1; return r
    def p(self): r = f'%p{self.pc}'; self.pc += 1; return r
    def d(self): r = f'%rd{self.dc}'; self.dc += 1; return r
    def a(self, *s): self.L.append('    ' + ' '.join(s))
    def out(self):
        regs = f'.reg .b32 %r<{self.rc}>;\n    .reg .f32 %f<{self.fc}>;\n    .reg .b64 %rd<{self.dc}>;\n    .reg .pred %p<{self.pc}>;'
        return regs + '\n' + '\n'.join(self.L)

g = G()
hdr = """// beagle_raw.ptx - hand-written raw-PTX Beagle scoring kernel (generated, register-allocated).
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 4 .b8 smem[];
.entry beagle_raw(
    .param .u32 pn, .param .u64 ps, .param .u64 po, .param .u64 pv,
    .param .u32 pC, .param .u64 pi, .param .u32 pic, .param .u64 pc,
    .param .u64 pr, .param .u32 phs, .param .u64 phd, .param .u32 pf)
{
    .local .align 4 .b8 clipV[132];
    .local .align 4 .b8 clipI[132];
"""
# allocate fixed regs
rbid, rtid, rne, rC, ric, rhs, rfit = (g.r() for _ in range(7))
rdps, rdpo, rdpv, rdpi, rdpc, rdpr, rdph = (g.d() for _ in range(7))
rstart, rlen = g.r(), g.r()
# staging loop regs
i, rt, r4, f0, r5 = g.r(), g.r(), g.r(), g.f(), g.r()
# stack base, sp, cl, accs
rspb, rsp, rcl, rlwb, rlfb = (g.r() for _ in range(5))
rcnt, rmis, rsc = g.r(), g.r(), g.r()
fSX, fSY, fSXX, fSXY, fSYY = (g.f() for _ in range(5))
rew, ri, rj, rk = (g.r() for _ in range(4))
# helpers
def push(v):
    st = g.r()
    g.a(f'mul.u32 {st}, {rsp}, 4;')          # to be refined: index in shared
    g.a(f'add.u32 {st}, {st}, {rspb};')
    g.a(f'st.shared.f32 [{st}], {v};')
    g.a(f'add.u32 {rsp}, {rsp}, 1;')
def pop(dst):
    g.a(f'sub.u32 {rsp}, {rsp}, 1;')
    st = g.r()
    g.a(f'mul.u32 {st}, {rsp}, 4;')
    g.a(f'add.u32 {st}, {st}, {rspb};')
    g.a(f'ld.shared.f32 {dst}, [{st}];')
def peek(dst):
    st = g.r()
    g.a(f'sub.u32 {st}, {rsp}, 1;')
    g.a(f'mul.u32 {st}, {st}, 4;')
    g.a(f'add.u32 {st}, {st}, {rspb};')
    g.a(f'ld.shared.f32 {dst}, [{st}];')
def top2(fx, fy):
    pop(fx); pop(fy)
def push_result(f):
    push(f)

# -------- prologue --------
g.a(f'mov.u32 {r0}, %ctaid.x;')
g.a(f'mov.u32 {rtid}, %tid.x;')
g.a(f'ld.param.u32 {rne}, [pn];')
g.a(f'ld.param.u32 {rC}, [pC];')
g.a(f'ld.param.u32 {rpi}, [pic];')
g.a(f'ld.param.u32 {rhs}, [phs];')
g.a(f'ld.param.u32 {rfit}, [pf];')   # NOTE rfit used before assigned: fix below
rfit = g.r(); print("reassign", rfit)
g.a(f'ld.param.u32 {rfit}, [pf];')
g.a(f'ld.param.u64 {rdps}, [ps];  cvta.to.global.u64 {rdps}, {rdps};')
g.a(f'ld.param.u64 {rdpo}, [po];  cvta.to.global.u64 {rdpo}, {rdpo};')
g.a(f'ld.param.u64 {rdpv}, [pv];  cvta.to.global.u64 {rdpv}, {rdpv};')
g.a(f'ld.param.u64 {rdpi}, [pi];  cvta.to.global.u64 {rdpi}, {rdpi};')
g.a(f'ld.param.u64 {rdpyc}, [pc]; cvta.to.global.u64 {rdpyc}, {rdpyc};')
g.a(f'ld.param.u64 {rdpr}, [pr];  cvta.to.global.u64 {rdpr}, {rdpr};')
g.a(f'ld.param.u64 {rdph}, [phd]; cvta.to.global.u64 {rdph}, {rdph};')
# script bounds
d1, d2 = g.d(), g.d()
g.a(f'mul.wide.u32 {d1}, {r0}, 4;')
g.a(f'add.s64 {d1}, {rdps}, {d1};')
g.a(f'ld.global.u32 {g.r()} , [{d1}];')
# fix immediately: use dedicated regs
print('gen draft ended - will rewrite fully')
