"""Table S17 and Figure S6 from the fitted-design replication's fresh p-values."""
import csv
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta,binomtest

OUT=Path(os.environ['WADAL_EMPIRICAL_OUTPUT'])/'fitted'
METHODS=('PY','MAX','COM','MAX2','max-k','adaL_E','WadaL_E')
PANELS=(('SizeOP100_EW','profitability'),('SizeInv100_EW','investment'))
LAWS=((120,'t5'),(180,'t5'),(240,'t5'),(240,'normal'),(240,'chisq10'))
DIRECTIONS=(('sparse_m1','1 active'),('sparse_m5','5 active'),('sparse_m20','20 active'),('R0_PC1','Leading eigenvector'),('R0_min_eigencontrast','Smallest eigenvector'))
def read(name):
    with (OUT/name).open() as f: return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def estimate(records,method):
    n=len(records)
    if n!=200:raise ValueError(f'Expected 200 independent evaluations; found {n}')
    k=sum(float(r[method])<.05 for r in records)
    lo=0. if k==0 else beta.ppf(.025,k,n-k+1)
    hi=1. if k==n else beta.ppf(.975,k+1,n-k)
    return k,100*k/n,100*lo,100*hi
def main():
    groups=defaultdict(list); signals=defaultdict(list)
    for r in read('fitted_null_draws.csv'):
        if r['role']=='evaluation':groups[(r['family'],int(r['T']),r['law'])].append(r)
    for r in read('fitted_power_draws.csv'):signals[(r['family'],r['direction'],float(r['delta']))].append(r)
    tab=[]; values=[]; cells=[]
    for fam,name in PANELS:
        tab.append(r'\multicolumn{9}{@{}l@{}}{\textit{100 size--'+name+r' portfolios (equal weighted)}}\\*')
        for T,law in LAWS:
            label={'t5':r'$t_5$','normal':'Normal','chisq10':r'$\chi^2_{10}$'}[law]
            row=[]
            for method in METHODS:
                k,rate,lo,hi=estimate(groups[(fam,T,law)],method)
                rec=dict(family=fam,T=T,law=law,method=method,rejections=k,rate_percent=rate,ci_low=lo,ci_high=hi,holm_p='')
                values.append(rec);row.append(f'{rate:.1f}')
                if method in METHODS[-2:]: cells.append(rec)
            tab.append(' & '.join([str(T),label]+row)+r' \\')
        if name=='profitability': tab.append(r'\addlinespace[0.5ex]')
    ps=np.array([binomtest(r['rejections'],200,.05,alternative='greater').pvalue for r in cells]);order=np.argsort(ps)
    adjusted=np.minimum(1.,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    for i,adj in zip(order,adjusted):cells[i]['holm_p']=adj
    write('null_summary.csv',values)
    number_flagged = int(sum(adjusted < .05))
    flagged = ("none of the 20 cell-specific rejection rates exceeds 5\\% significantly" if number_flagged == 0
               else f"{number_flagged} of the 20 cell-specific rejection rates exceed 5\\% significantly")
    (OUT/'fitted_null.tex').write_text(TABLE.replace('@BODY@','\n'.join(tab)).replace('@FLAG@',flagged))
    curve=[]
    for fam, _ in PANELS:
        for direction, _ in DIRECTIONS:
            for method in METHODS[-2:]:
                for delta in (0,2,4,6):
                    g=groups[(fam,240,'t5')] if delta==0 else signals[(fam,direction,delta)]
                    k,rate,lo,hi=estimate(g,method)
                    curve.append(dict(family=fam,direction=direction,delta=delta,method=method,rejections=k,rate_percent=rate,ci_low=lo,ci_high=hi))
    write('power_summary.csv',curve)
    plot_power(curve)

TABLE = r"""\begin{table}[H]
\centering
\begin{minipage}{\linewidth}
\caption{Rejection rates in the fitted zero-alpha designs}\label{app:null}
\centering\small
\setlength{\tabcolsep}{3.2pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
$T$ & Law & PY & MAX & COM & MAX2 & max-$k$ & adaL & WadaL \\
\midrule
@BODY@
\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize
\textit{Notes.} Each entry is the percentage of 200 independent evaluations with $p<0.05$. For adaL and WadaL, @FLAG@ under one-sided exact binomial tests with the multiplicity adjustment of \citet{Holm1979}.
\end{minipage}
\end{table}
"""

def plot_power(rows):
    dirs=[('R0_PC1','Largest\neigenvalue'),('R0_min_eigencontrast','Smallest\neigenvalue'),('sparse_m1','Sparse\n$m=1$'),('sparse_m5','Sparse\n$m=5$'),('sparse_m20','Sparse\n$m=20$')]
    plt.rcParams.update({'font.family':'serif','font.size':9.5,'axes.labelsize':9.5,'axes.titlesize':9.5,'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(2,5,figsize=(6.2,4.4),sharex=True,sharey=True)
    for i,family in enumerate([code for code, _ in PANELS]):
        for j,(direction,title) in enumerate(dirs):
            ax=axes[i,j]
            for variant,color,marker,line,label,offset in [('adaL_E','#1f77b4','o','-','adaL',-.045),('WadaL_E','#d55e00','D','--','WadaL',.045)]:
                found = [next(r for r in rows if (r['family'],r['method'],r['direction'],r['delta']) ==
                                    (family,variant,direction,delta)) for delta in (0,2,4,6)]
                x=np.array([0.,2.,4.,6.]); y=np.array([float(r['rate_percent']) for r in found]); lo=np.array([float(r['ci_low']) for r in found]);hi=np.array([float(r['ci_high']) for r in found])
                ax.plot(x,y,color=color,marker=marker,linestyle=line,linewidth=1.2,markersize=4,label=label)
                ax.errorbar(x+offset,y,yerr=np.vstack([y-lo,hi-y]),fmt='none',ecolor=color,elinewidth=.65,capsize=2,alpha=.8)
            ax.set_ylim(0,100);ax.set_xlim(-.4,6.4);ax.set_xticks([0,2,4,6]);ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color='.9',linewidth=.5);ax.spines[['top','right']].set_visible(False)
            if i==0:ax.set_title(title,pad=9)
            if j==0:ax.set_ylabel(('Profitability' if i==0 else 'Investment')+'\nRejection (%)')
            if i==1:ax.set_xlabel(r'Strength $\delta$')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005),handlelength=3,columnspacing=2)
    fig.subplots_adjust(left=.115,right=.995,bottom=.16,top=.88,wspace=.19,hspace=.36)
    path=OUT/'fitted_power.pdf';fig.savefig(path,bbox_inches='tight',pad_inches=.04);plt.close(fig)

if __name__=='__main__': main()
