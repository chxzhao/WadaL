"""Rebuild the fifteen reported tables and all 44,800 plotted values from aggregate counts."""
from argparse import ArgumentParser
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

parser=ArgumentParser(description=__doc__)
parser.add_argument('summary',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
TABLES=args.output/'tables'
DATA=args.output/'figures'/'data'
TEMPLATES=Path(__file__).resolve().parent/'layouts'
for path in (TABLES, DATA): path.mkdir(parents=True,exist_ok=True)
METHODS = ['PY','MAX','COM','MAX2','max-k','adaL','WadaL']
COMPARATORS = METHODS[:-1]
LAWS = ['normal','t5','mixnorm','chisq10']
LAW_TEX = {'normal':'Gaussian','t5':r'$t_5$','mixnorm':'Mixture','chisq10':r'$\chi^2_{10}$'}
LAW_PLOT = {'normal':r'(a) Gaussian','t5':r'(b) Standardized $t_5$',
            'mixnorm':r'(c) Mixture normal','chisq10':r'(d) Standardized $\chi^2_{10}$'}
BANDS = [(1,5),(6,20),(21,50),(51,100),(101,200)]
METHOD_TEX = {m:m for m in METHODS}
METHOD_TEX['max-k'] = r'max-$k$'

rates=pd.read_csv(args.summary/'rates.csv.gz')
paired=pd.read_csv(args.summary/'paired.csv.gz')
sensitivity=pd.read_csv(args.summary/'calibration_sensitivity_differences.csv.gz')
assert len(rates)==92288 and len(paired)==76800 and len(sensitivity)==23072
assert paired.groupby('mode').size().eq(19200).all()
for frame in (rates,paired):
    frame['law'] = pd.Categorical(frame['law'],categories=LAWS,ordered=True)
rates = rates.sort_values(['model','law','T','N','mode','m','method'])
size = rates[rates['m']==0]
power = rates[(rates['m']>0)&rates['mode'].isin(['native','calibrated'])]
assert len(power)==44800

def save_csv(stem, frame):
    frame.to_csv(TABLES/(stem+'.csv'),index=False,float_format='%.12g')

def write_table(stem, body):
    template=(TEMPLATES/(stem+'.tex')).read_text()
    (TABLES/(stem+'.tex')).write_text(template.replace('@@BODY@@','\n'.join(body)))

def pct(value, decimals):
    # Input rates are exact integer ratios; discard floating-point noise in the mean.
    number=Decimal(format(100*value,'.13g'))
    return str(number.quantize(Decimal(1).scaleb(-decimals),rounding=ROUND_HALF_UP))

def rate_row(part):
    indexed=part.set_index('method')['rate']
    assert set(indexed.index)==set(METHODS) and len(indexed)==7
    return [float(indexed[m]) for m in METHODS]


def percentages(values,decimals=1,bold_max=False):
    best=max(values)
    result=[]
    for value in values:
        text=pct(value,decimals)
        if bold_max and abs(value-best)<1e-12:
            text=r'\textbf{'+text+'}'
        result.append(text)
    return result


method_header=' & '.join(METHOD_TEX[m] for m in METHODS)

native_size = size[size['mode']=='native']
for model in range(1,5):
    save_csv(f'table_size_model{model}',native_size[native_size['model']==model])
for n in (100,200,400):
    body=[]
    for model in range(1,5):
        for j,law in enumerate(LAWS):
            part=native_size[(native_size['model']==model)&(native_size['N']==n)&(native_size['law']==law)]
            values=[pct(x,1) for time in (100,200) for x in rate_row(part[part['T']==time])]
            names={'normal':'Normal','t5':r'$t_5$','mixnorm':'MixNorm','chisq10':r'$\chi^2_{10}$'}
            body.append(' & '.join([f'M{model}' if j==0 else '',names[law],*values])+r' \\')
        if model<4: body.append(r'\specialrule{.3pt}{1.2pt}{1.2pt}')
    write_table(f'table_size_n{n}', body)
band_frames=[]
for mode in ['native','calibrated']:
    for model in range(1,5):
        for low,high in BANDS:
            part=power[(power['mode']==mode)&(power['model']==model)&power['m'].between(low,high)]
            assert len(part)==4*(high-low+1)*7
            for method in METHODS:
                sample=part[part['method']==method]
                band_frames.append(dict(mode=mode,model=model,m_low=low,m_high=high,
                    innovation_laws=4,support_sizes=high-low+1,design_points=len(sample),method=method,
                    descriptive_mean_power=float(sample['rate'].mean()),n=1000,B=199,
                    reference_n=999 if mode=='calibrated' else 0,display_bands_pre_specified=False))
bands=pd.DataFrame(band_frames)
for mode,stem,label,caption in [
    ('calibrated','table_2_power_bands','tab:bands','Independent-null adjusted power by model and support-size range (percent).'),
    ('native','table_A6_native_power_bands','tab:app-native-bands','Native power by model and support-size range (percent).')]:
    sample=bands[bands['mode']==mode]
    save_csv(stem,sample)
    body=[]
    for model in range(1,5):
        for low,high in BANDS:
            values=sample[(sample['model']==model)&(sample['m_low']==low)].set_index('method')['descriptive_mean_power']
            ordered=[float(values[m]) for m in METHODS]
            body.append(' & '.join([str(model),f'{low}--{high}',*percentages(ordered,2,True)])+r' \\')
        if model<4:body.append(r'\addlinespace[3pt]')
    write_table(stem, body)


paired['Holm_positive']=(paired['difference']>0)&paired['holm_reject_005']
paired['Holm_negative']=(paired['difference']<0)&paired['holm_reject_005']
global_pair=paired.groupby(['mode','comparator'],observed=True).agg(
    mean_difference=('difference','mean'),Holm_positive=('Holm_positive','sum'),
    Holm_negative=('Holm_negative','sum'),design_points=('difference','size')).reset_index()
save_csv('table_3_paired',global_pair[global_pair['mode'].isin(['native','calibrated'])])
body=[]
for comp in COMPARATORS:
    vals=[]
    for mode in ['native','calibrated']:
        row=global_pair[(global_pair['mode']==mode)&(global_pair['comparator']==comp)].iloc[0]
        assert row.design_points==3200
        vals += [f'{100*row.mean_difference:+.2f}',str(int(row.Holm_positive)),str(int(row.Holm_negative))]
    body.append(' & '.join([METHOD_TEX[comp],*vals])+r' \\')
write_table('table_3_paired', body)


# Appendix A1--A4: each native/adjusted pair is printed in a single cell.
for model in range(1,5):
    part=size[(size['model']==model)&size['mode'].isin(['native','calibrated'])]
    stem=f'table_A{model}_size_model{model}'
    save_csv(stem,part)
    body=[]
    for law in LAWS:
        for T in [100,200]:
            for N in [100,200,400]:
                selection=part[(part['law']==law)&(part['T']==T)&(part['N']==N)]
                native=rate_row(selection[selection['mode']=='native'])
                adjusted=rate_row(selection[selection['mode']=='calibrated'])
                pairs=[f'{100*a:.1f} / {100*b:.1f}' for a,b in zip(native,adjusted)]
                body.append(' & '.join([LAW_TEX[law],str(N),str(T),*pairs])+r' \\')
        if law!=LAWS[-1]:body.append(r'\addlinespace[3pt]')
    write_table(stem, body)


size_summary=size[size['mode'].isin(['native','calibrated'])].groupby(['mode','method'],observed=True)['rate'].agg(['min','mean','max']).reset_index()
save_csv('table_A5_size_ranges',size_summary)
body=[]
for method in METHODS:
    vals=[]
    for mode in ['native','calibrated']:
        row=size_summary[(size_summary['mode']==mode)&(size_summary['method']==method)].iloc[0]
        vals += [f'{100*row[k]:.2f}' for k in ['min','mean','max']]
    body.append(' & '.join([METHOD_TEX[method],*vals])+r' \\')
write_table('table_A5_size_ranges', body)


law_means=power.groupby(['mode','model','law','method'],observed=True)['rate'].mean().rename('descriptive_mean_power').reset_index()
save_csv('table_A7_power_by_law',law_means)
body=[]
for panel,mode in [('A','native'),('B','calibrated')]:
    if body:body.append(r'\midrule')
    name='native power' if mode=='native' else 'independent-null adjusted power'
    body.append(r'\multicolumn{9}{l}{\textit{Panel '+panel+': '+name+r'}} \\')
    for model in range(1,5):
        for law in LAWS:
            values=law_means[(law_means['mode']==mode)&(law_means['model']==model)&(law_means['law']==law)].set_index('method')['descriptive_mean_power']
            body.append(' & '.join([str(model),LAW_TEX[law],*percentages([float(values[m]) for m in METHODS],2,True)])+r' \\')
        if model<4:body.append(r'\addlinespace[2pt]')
write_table('table_A7_power_by_law', body)


model_pair=paired[paired['mode'].isin(['native','calibrated'])].groupby(['mode','model','comparator'],observed=True).agg(
    mean_difference=('difference','mean'),Holm_positive=('Holm_positive','sum'),Holm_negative=('Holm_negative','sum'),design_points=('difference','size')).reset_index()
save_csv('table_A8_model_paired',model_pair)
body=[]
for model in range(1,5):
    for comp in COMPARATORS:
        vals=[]
        for mode in ['native','calibrated']:
            row=model_pair[(model_pair['mode']==mode)&(model_pair['model']==model)&(model_pair['comparator']==comp)].iloc[0]
            assert row.design_points==800
            vals += [f'{100*row.mean_difference:+.2f}',str(int(row.Holm_positive)),str(int(row.Holm_negative))]
        body.append(' & '.join([str(model),METHOD_TEX[comp],*vals])+r' \\')
    if model<4:body.append(r'\addlinespace[3pt]')
write_table('table_A8_model_paired', body)


save_csv('table_A9_reference_sensitivity',global_pair[global_pair['mode'].isin(['calibrated','calibrated_even','calibrated_odd'])])
body=[]
for comp in COMPARATORS:
    vals=[]
    for mode in ['calibrated','calibrated_even','calibrated_odd']:
        row=global_pair[(global_pair['mode']==mode)&(global_pair['comparator']==comp)].iloc[0]
        vals.append(f'{100*row.mean_difference:+.2f}')
    body.append(' & '.join([METHOD_TEX[comp],*vals])+r' \\')
write_table('table_A9_reference_sensitivity', body)


local=[]
for method in METHODS:
    for label,mask in [('Power',sensitivity['m']>0),('Size',sensitivity['m']==0)]:
        values=sensitivity.loc[mask&sensitivity['method'].eq(method),'absolute_half_difference']
        assert len(values)==(3200 if label=='Power' else 96)
        local.append(dict(method=method,scope=label,design_points=len(values),
                          mean_absolute_half_difference=float(values.mean()),
                          maximum_absolute_half_difference=float(values.max())))
local=pd.DataFrame(local)
save_csv('table_A10_local_bank_sensitivity',local)
body=[]
for method in METHODS:
    vals=[]
    for label in ['Power','Size']:
        row=local[(local['method']==method)&(local['scope']==label)].iloc[0]
        vals += [f'{100*row.mean_absolute_half_difference:.2f}',f'{100*row.maximum_absolute_half_difference:.2f}']
    body.append(' & '.join([METHOD_TEX[method],*vals])+r' \\')
write_table('table_A10_local_bank_sensitivity', body)




for mode in ('calibrated','native'):
    for model in range(1,5):
        number=str(model) if mode=='calibrated' else 'A'+str(model)
        variant='adjusted' if mode=='calibrated' else 'native'
        point_values=power[(power['mode']==mode)&(power['model']==model)].sort_values(['law','m','method'])
        assert len(point_values)==5600
        point_values.to_csv(DATA/f'figure_{number}_model{model}_{variant}.csv',index=False,float_format='%.12g')


# The paper also reports two analytic signal-energy ratios and scalar power contrasts.
from scipy import linalg
import json
adjusted=power[power['mode']=='calibrated'].pivot(index=['model','law','m'],columns='method',values='rate').reset_index()
energy={}
for model,rho in ((1,.7),(3,.6)):
    d=np.arange(200)
    ar=rho**np.abs(d[:,None]-d[None,:])
    precision=linalg.inv(ar) if model==1 else ar
    energy[model]=dict(one=float(np.trace(precision)/200),all=float(precision.sum()/200))
contrast=adjusted['WadaL']-adjusted['adaL']
numbers=dict(
    energy_ratio_at_support_one_and_200=energy,
    size_means=size[size['mode']=='native'].groupby('method')['rate'].mean().to_dict(),
    overall_adjusted_power_gain_pp=float(100*contrast.mean()),
    model1_midrange_gain_pp=float(100*contrast[(adjusted['model']==1)&adjusted['m'].between(6,20)].mean()),
    model3_number_of_positive_differences=int((contrast[adjusted['model']==3]>0).sum()))
(args.output/'paper_numbers.json').write_text(json.dumps(numbers,indent=2)+'\n')
