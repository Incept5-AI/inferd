#!/bin/bash
# kernsum.sh <report.nsys-rep> [steps] : per-kernel totals (ms per step if steps given)
nsys stats -r cuda_gpu_kern_sum -f csv "$1" 2>/dev/null | python3 -c "
import sys,csv
steps=float(sys.argv[1]) if len(sys.argv)>1 else 1
h=None; tot=0; out=[]
for r in csv.reader(sys.stdin):
  if r and r[0].startswith('Time'): h=r; continue
  if h and len(r)==len(h):
    d=dict(zip(h,r)); n=d['Name']
    if 'cutlass' in n:
      if 'GroupProblemShape' in n: n='cutlass fp4 grouped (MoE)'
      elif 'float_ue8m0' in n: n='cutlass mx8'
      elif 'Sm80' in n or 'kernel::Gemm<' in n: n='cutlass bf16 (sm80)'
      else: n='cutlass ' + ('fp4' if 'float_e2m1' in n else 'fp8') + (' res' if 'homogeneous_multiply_add' in n or 'bfloat16_t, cute::tuple<long, cute::C<1>' in n else '')
    t=float(d['Total Time (ns)'])/1e6; tot+=t
    out.append((t,int(d['Instances']),float(d['Avg (ns)'])/1e3,n[:90]))
for t,i,a,n in out: print(f'{t/steps:8.2f} ms/step {i/steps:6.0f}x avg {a:8.1f} us  {n}')
print(f'{tot/steps:8.2f} ms/step total')
" ${2:-1}
