"""Tables 6 and 10 (MOPSO vs exact fronts) with N_A / N_E, generated from results/.   python make_mopso_tables.py results"""
import json,glob,sys,numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import hv_ratio, num, pm
R=sys.argv[1] if len(sys.argv)>1 else 'results'
DAYS=[("Winter","20240110","10 Jan (WD)"),("Winter","20240120","20 Jan (WE)"),("Spring","20240410","10 Apr (WD)"),("Spring","20240420","20 Apr (WE)"),
      ("Summer","20240710","10 Jul (WD)"),("Summer","20240720","20 Jul (WE)"),("Autumn","20241010","10 Oct (WD)"),("Autumn","20241020","20 Oct (WE)")]
def runs(pair,d,a,t): return [json.load(open(f)) for f in sorted(glob.glob(f'{R}/mopso_{pair}_{d}_{a}_{t}_s*.json'))]
def front(pair,d,a,t): return np.array(json.load(open(f'{R}/lp_front_{pair}_{d}_{a}_{t}.json'))['front'])
def exact_n(P,deg):
    if deg: return 1
    keep=[]
    for i,p in enumerate(P):
        dom=any((np.all(o>=p-1e-9) and np.any(o>p+1e-6)) for o in P)
        if not dom and not any(np.allclose(p,P[j],rtol=1e-6,atol=1e-3) for j in keep): keep.append(i)
    return len(keep)
def nA(rs,ks):
    U=[len(np.unique(np.round(np.array(r['F'])[:,ks],6),axis=0)) for r in rs]
    return f"{np.mean(U):.0f}" if min(U)==max(U) else f"{np.mean(U):.0f} ({min(U)}--{max(U)})"
def rng(x,fmt,scale=1):
    lo,hi=x.min()/scale,x.max()/scale
    a,b=fmt(lo),fmt(hi)
    return a if a==b else f"{a}--{b}"
k=lambda v: num(v,0,False)
# ---- f1-f4
rows=[]
for TT in ['T1','T2']:
    rows.append(r"\multicolumn{10}{l}{\textit{Tariff %s}} \\" % TT[1])
    for s,d,lab in DAYS:
        rs=runs('f1-f4',d,200,TT); F0=front('f1-f4',d,200,TT); deg=np.ptp(F0[:,0])<=0.005
        Fs=[np.array(r['F']) for r in rs]
        fb1=[F[r['fb'],0] for F,r in zip(Fs,rs)]; fb4=[F[r['fb'],3] for F,r in zip(Fs,rs)]
        hv=[hv_ratio(F[:,[0,3]],F0) for F in Fs]; hv=[h for h in hv if h is not None]
        e1=f"{F0[:,0].max():.3f}" if deg else f"{F0[:,0].min():.3f}--{F0[:,0].max():.3f}"
        e4=num(F0[:,1].max()/1e3) if deg else f"{num(F0[:,1].min()/1e3)} -- {num(F0[:,1].max()/1e3)}"
        rows.append(f"{s} & {lab} & {e1} & {e4} & {pm(fb1,3)} & {pm(fb4,0,1e3,True)} & {pm([r['sp'] for r in rs],3)} & {'--' if deg or not hv else pm(hv,2)} & {nA(rs,[0,3])} & {exact_n(F0,deg)} \\\\")
t1=r'''\begin{table*}[t]
\caption{$f_1$--$f_4$ at $\alpha=200$, both tariffs. Exact front ranges
(MILP), MOPSO fuzzy best compromise and spacing $S_p$, and hypervolume
ratio of the MOPSO archive to the exact front (HV; 1 = exact; --:
single-point front). Mean $\pm$ std over five seeds; no $\pm$ means std
$<$ last digit. $N_{\mathrm{A}}$: number of distinct non-dominated solutions in the MOPSO archive (mean and range over seeds; capacity 200); $N_{\mathrm{E}}$: number of distinct exact $\varepsilon$-constraint points (21 $\varepsilon$ values; 1 = single point).}
\centering\small
\adjustbox{max width=\textwidth}{%
\begin{tabular}{llrrrrrrrr}
\hline
\textbf{Season} & \textbf{Date} & \textbf{Exact $f_1$} & \textbf{Exact $f_4$ (k\textyen{})}
& \textbf{Fuzzy $f_1$} & \textbf{Fuzzy $f_4$ (k\textyen{})} & \textbf{$S_p$} & \textbf{HV} & \textbf{$N_{\mathrm{A}}$} & \textbf{$N_{\mathrm{E}}$} \\
\hline
'''+"\n".join(rows)+r'''
\hline
\end{tabular}}
\label{tab:mopso_f1f4}
\end{table*}'''
open('tbl_mopso_f1f4.tex','w').write(t1)
# ---- f2-f3
rows=[]
for s,d,lab in DAYS:
    c=[s,lab]
    for a in [200,1000]:
        rs=runs('f2-f3',d,a,'T1'); F0=front('f2-f3',d,a,'T1'); deg=np.ptp(F0[:,0])<1.0
        Fs=[np.array(r['F']) for r in rs]
        hv=[hv_ratio(F[:,[1,2]],F0) for F in Fs]; hv=[h for h in hv if h is not None]
        fb2=np.mean([F[r['fb'],1] for F,r in zip(Fs,rs)])/1e3; fb3=np.mean([F[r['fb'],2] for F,r in zip(Fs,rs)])/1e3
        c+=[f"{F0[:,0].min()/1e3:.1f}--{F0[:,0].max()/1e3:.1f}",f"{F0[:,1].min()/1e3:.1f}--{F0[:,1].max()/1e3:.1f}",
            f"{fb2:.1f} / {fb3:.1f}", '--' if deg or not hv else pm(hv,2), nA(rs,[1,2]), str(exact_n(F0,deg))]
    rows.append(" & ".join(c)+r" \\")
t2=r'''\begin{table*}[t]
\caption{$f_2$--$f_3$ (MWh/day), price-independent. Exact ranges from
MILP; MOPSO fuzzy best ($f_2$ / $f_3$, mean of five seeds) and HV ratio
to the exact front. --: degenerate front. $N_{\mathrm{A}}$, $N_{\mathrm{E}}$: distinct non-dominated solutions in the MOPSO archive (mean and range over seeds; capacity 200) and exact $\varepsilon$-constraint points (21 $\varepsilon$ values).}
\centering\small
\adjustbox{max width=\textwidth}{%
\begin{tabular}{llrrrrrrrrrrrr}
\hline
& & \multicolumn{6}{c}{$\alpha=200$} & \multicolumn{6}{c}{$\alpha=1{,}000$} \\
\textbf{Season} & \textbf{Date} & \textbf{Exact $f_2$} & \textbf{Exact $f_3$} & \textbf{Fuzzy} & \textbf{HV} & \textbf{$N_{\mathrm{A}}$} & \textbf{$N_{\mathrm{E}}$}
& \textbf{Exact $f_2$} & \textbf{Exact $f_3$} & \textbf{Fuzzy} & \textbf{HV} & \textbf{$N_{\mathrm{A}}$} & \textbf{$N_{\mathrm{E}}$} \\
\hline
'''+"\n".join(rows)+r'''
\hline
\end{tabular}}
\label{tab:mopso_f2f3}
\end{table*}'''
open('tbl_mopso_f2f3.tex','w').write(t2)
print(t1.split('\\hline')[2][:3000]); print(t2.split('\\hline')[2])
