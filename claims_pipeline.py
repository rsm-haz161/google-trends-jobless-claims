"""State-level initial claims and Google Trends: reference-week preparation, forecast alignment and EDA."""
from pathlib import Path
import argparse, json, hashlib, io, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/'config/google_trends_settings.json').read_text())
FORECAST = json.loads((ROOT/'config/forecast_settings.json').read_text())
IDS = {s: s+'ICLAIMS' for s in CONFIG['states']}
START, END = '2016-01-02', '2026-01-03'
OUT = ROOT/'processed'
RES = ROOT/'results'
RAW = ROOT/'raw_claims'
RUNS = {'main':'raw','robustness':'raw_robustness_test'}
KEYS = ['state','period','week_end']

def require(ok, msg):
    if not ok: raise ValueError(msg)

def trends_data():
    frames, audit = {}, []
    for run, folder in RUNS.items():
        parts=[]
        for state in IDS:
            for period, cfg in CONFIG['periods'].items():
                path=ROOT/folder/f"{state}_ub_{cfg['sample_years'].replace('-', '_')}.csv"
                d=pd.read_csv(path,skiprows=2,dtype=str)
                require(d.shape[1]==2, f'{path}: expected two columns')
                d.columns=['week_start','GT']
                d['week_start']=pd.to_datetime(d.week_start,errors='raise')
                d['GT']=pd.to_numeric(d.GT,errors='raise')
                d=d.sort_values('week_start').reset_index(drop=True)
                expected=pd.date_range(cfg['suggested_query_start'],cfg['suggested_query_end'],freq='W-SUN')
                require(d.week_start.tolist()==expected.tolist(), f'{path}: unexpected/missing/duplicate weeks')
                require(d.GT.notna().all() and d.GT.between(0,100).all(), f'{path}: invalid GT')
                d['week_end']=d.week_start+pd.Timedelta(days=6)
                d['state'],d['period']=state,period
                train=d.week_start.between(*pd.to_datetime(cfg['suggested_training_week_start']))
                test=d.week_start.between(*pd.to_datetime(cfg['suggested_test_week_start']))
                require(not (train & test).any(),f'{path}: overlapping splits')
                d['sample']=np.select([train,test],['train','test'],default='boundary')
                d['cross_year_week']=d.week_start.dt.year.ne(d.week_end.dt.year)
                d['gt_download']=run
                audit.append(dict(run=run,state=state,period=period,source_file=str(path.relative_to(ROOT)),n=len(d),start=d.week_start.min(),end=d.week_start.max(),missing=int(d.GT.isna().sum()),duplicates=int(d.week_start.duplicated().sum()),zeros=int(d.GT.eq(0).sum()),minimum=d.GT.min(),maximum=d.GT.max(),train=int(train.sum()),test=int(test.sum()),boundary=int((~(train|test)).sum()),cross_year_weeks=int(d.cross_year_week.sum())))
                parts.append(d)
        frames[run]=pd.concat(parts,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        require(not frames[run].duplicated(KEYS).any(),'Duplicate keys in Trends')
    return frames,pd.DataFrame(audit)

def get_claims():
    RAW.mkdir(exist_ok=True)
    claims, audit, manifest=[],[],[]
    for state, sid in IDS.items():
        url=f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}&coed={END}'
        path=RAW/f'{sid}.csv'
        source='existing local CSV (retrieval date not independently verified)'
        if not path.exists():
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=30) as response: raw=response.read()
                probe=pd.read_csv(io.BytesIO(raw),nrows=2)
                require(sid in probe.columns and len(probe.columns)==2,'Invalid FRED response')
                path.write_bytes(raw)
                source='downloaded from FRED '+datetime.now(timezone.utc).isoformat()
            except Exception as e:
                raise RuntimeError(f'Cannot retrieve {sid}. Download {url} in browser and save as {path}, then rerun.') from e
        d=pd.read_csv(path,na_values=['.'])
        require(len(d.columns)==2 and sid in d.columns,f'{path}: must contain observation date and {sid}')
        date_col=next(c for c in d.columns if c!=sid)
        d=d.rename(columns={date_col:'week_end',sid:'claims'})
        d['week_end']=pd.to_datetime(d.week_end,errors='raise')
        d['claims']=pd.to_numeric(d.claims,errors='raise')
        d=d.sort_values('week_end').reset_index(drop=True)
        require(d.week_end.notna().all() and d.week_end.dt.dayofweek.eq(5).all(),f'{path}: invalid Saturday date')
        require(not d.week_end.duplicated().any(),f'{path}: duplicate dates')
        d=d[d.week_end.between(START,END)].copy()
        expected=pd.date_range(START,END,freq='W-SAT')
        absent=expected.difference(d.week_end)
        audit.append(dict(state=state,series_id=sid,n=len(d),start=d.week_end.min(),end=d.week_end.max(),missing_calendar_weeks=len(absent),missing_values=int(d.claims.isna().sum()),nonpositive=int(d.claims.le(0).sum()),noninteger=int((d.claims.dropna()%1!=0).sum())))
        d['state']=state
        d['log_claims']=np.log(d.claims.where(d.claims>0))
        claims.append(d)
        manifest.append(dict(state=state,series_id=sid,url=url,file=str(path.relative_to(ROOT)),source=source,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(manifest).to_csv(RES/'claims_sources.csv',index=False)
    pd.DataFrame(audit).to_csv(RES/'claims_raw_audit.csv',index=False)
    return pd.concat(claims,ignore_index=True)

def merge_claims(frames, claims):
    merged, checks, flags={},[],[]
    for run,t in frames.items():
        d=t.merge(claims,on=['state','week_end'],how='left',validate='one_to_one',indicator=True)
        d['claims_match']=d['_merge'].eq('both')
        d=d.drop(columns='_merge')
        d['claims_outlier_flag']=False
        for (s,p),g in d.groupby(['state','period']):
            formal=g[g['sample']!='boundary']
            # Flag unusual values with a descriptive, within-series IQR rule; never remove them.
            valid=formal.claims.dropna()
            q1,q3=valid.quantile([.25,.75]); iqr=q3-q1
            flag=g.claims.notna() & ((g.claims<q1-1.5*iqr)|(g.claims>q3+1.5*iqr))
            d.loc[g.index,'claims_outlier_flag']=flag
            for i in g.index[flag]:
                flags.append(dict(run=run,state=s,period=p,week_end=d.at[i,'week_end'],claims=d.at[i,'claims'],lower=q1-1.5*iqr,upper=q3+1.5*iqr,sample=d.at[i,'sample']))
            checks.append(dict(run=run,state=s,period=p,rows=len(g),formal_rows=len(formal),unmatched=int((~g.claims_match).sum()),missing_claims=int(g.claims.isna().sum()),nonpositive=int(g.claims.le(0).sum()),missing_log=int(g.log_claims.isna().sum()),flagged=int(flag.sum())))
        merged[run]=d.sort_values(KEYS).reset_index(drop=True)
    audit=pd.DataFrame(checks)
    audit.to_csv(RES/'merge_audit.csv',index=False)
    pd.DataFrame(flags,columns=['run','state','period','week_end','claims','lower','upper','sample']).to_csv(RES/'claims_outlier_flags.csv',index=False)
    require(audit[['unmatched','missing_claims','nonpositive','missing_log']].sum().sum()==0,'Claims data quality failure; inspect results/merge_audit.csv before proceeding.')
    return merged

def eda(frames, prefix, variables):
    stats,adfs,corr=[],[],[]
    figdir=RES/f'{prefix}_figures'; figdir.mkdir(exist_ok=True)
    for run,d in frames.items():
        for (state,period),g in d[d['sample']!='boundary'].groupby(['state','period']):
            g=g.sort_values('week_end')
            require(g.week_end.diff().dropna().eq(pd.Timedelta(days=7)).all(),'Non-contiguous formal sample')
            for var in variables:
                x=g[var]; require(x.notna().all(),f'{var}: missing in EDA sample')
                stats.append(dict(run=run,state=state,period=period,variable=var,n=len(x),mean=x.mean(),std=x.std(ddof=1),minimum=x.min(),median=x.median(),maximum=x.max(),lag1_autocorrelation=x.autocorr(1)))
                if x.nunique()>1:
                    a=adfuller(x,regression='c',autolag='AIC')
                    adfs.append(dict(run=run,state=state,period=period,variable=var,adf_stat=a[0],p_value=a[1],used_lag=a[2],nobs=a[3],critical_1pct=a[4]['1%'],critical_5pct=a[4]['5%'],critical_10pct=a[4]['10%'],reject_unit_root_5pct=a[1]<.05))
                else:
                    adfs.append(dict(run=run,state=state,period=period,variable=var,reject_unit_root_5pct=None))
                if run=='main' or var=='GT':
                    fig,ax=plt.subplots(figsize=(10,3.2)); ax.plot(g.week_end,x,lw=1.15)
                    test=g[g['sample']=='test']; ax.axvline(test.week_end.min(),ls='--',color='gray',label='Test starts')
                    ax.set(title=f'{state} | {period.replace("_"," ")} | {var} ({run})',xlabel='Reference week ending Saturday',ylabel=var); ax.legend(loc='best'); fig.tight_layout(); fig.savefig(figdir/f'{run}_{state}_{period}_{var}_series.png',dpi=150); plt.close(fig)
                    if x.nunique()>1:
                        fig,ax=plt.subplots(figsize=(9,3.2)); plot_acf(x,lags=min(52,len(x)-1),ax=ax,zero=False); ax.set(title=f'{state} | {period.replace("_"," ")} | ACF: {var} ({run})',xlabel='Lag (weeks)'); fig.tight_layout(); fig.savefig(figdir/f'{run}_{state}_{period}_{var}_acf.png',dpi=150); plt.close(fig)
            if 'claims' in variables:
                corr.append(dict(run=run,state=state,period=period,claims_GT_corr=g.claims.corr(g.GT),log_claims_GT_corr=g.log_claims.corr(g.GT)))
    pd.DataFrame(stats).to_csv(RES/f'{prefix}_descriptive_statistics.csv',index=False)
    pd.DataFrame(adfs).to_csv(RES/f'{prefix}_adf_results.csv',index=False)
    if corr: pd.DataFrame(corr).to_csv(RES/f'{prefix}_correlations.csv',index=False)

def overview(d):
    """Compact figure of all six formal main-download state-period series."""
    fig, axes = plt.subplots(6, 2, figsize=(12, 15), sharex='col')
    for i, state in enumerate(['CA', 'TX', 'MI']):
        for j, period in enumerate(['pre_pandemic', 'post_pandemic']):
            g = d[(d.state == state) & (d.period == period) & (d['sample'] != 'boundary')].sort_values('week_end')
            for k, (var, label) in enumerate([('log_claims', 'ln(Claims)'), ('GT', 'Search index')]):
                ax = axes[2*i+k, j]
                ax.plot(g.week_end, g[var], lw=1.0)
                ax.axvline(g.loc[g['sample'] == 'test', 'week_end'].min(), ls='--', color='gray', lw=1)
                ax.set_ylabel(label)
                ax.set_title(f'{state} | {"2016–2019" if j == 0 else "2022–2025"} | {label}', fontsize=10)
                ax.grid(alpha=.18)
    fig.suptitle('Weekly initial claims and Google Trends — main download\nDashed line: proposed test period begins', fontsize=14, y=.995)
    fig.tight_layout(rect=[0,0,1,.97])
    fig.savefig(RES/'combined_figures/main_overview.png', dpi=160)
    plt.close(fig)

def finalize_forecasts(merged):
    """Construct date-checked predictors within each contiguous state-period.

    The nominal forecast origin is Thursday of target week t. Historical
    information availability is assumed, not certified using real-time vintages.
    The first boundary row is context only; no lag may cross a period gap.
    """
    audits, tables = [], {}
    gt_lag = FORECAST['google_trends_lag_weeks']
    claims_lag = FORECAST['claims_lag_weeks']
    require((gt_lag, claims_lag)==(1,2), 'Update predictor names for changed lag design')
    for run, master in merged.items():
        d = master.sort_values(KEYS).reset_index(drop=True).copy()
        group = d.groupby(['state','period'],sort=False)
        require(group.week_end.diff().dropna().eq(pd.Timedelta(days=7)).all(), 'Non-contiguous forecast reference weeks')
        d['forecast_origin_nominal'] = d.week_end + pd.Timedelta(days=FORECAST['forecast_origin_offset_days_from_week_end'])
        require(d.forecast_origin_nominal.dt.dayofweek.eq(3).all(), 'Expected Thursday origin')
        d['GT_lag1'] = group.GT.shift(gt_lag)
        d['GT_lag1_week_end'] = group.week_end.shift(gt_lag)
        d['log_claims_lag2'] = group.log_claims.shift(claims_lag)
        d['claims_lag2_week_end'] = group.week_end.shift(claims_lag)
        for col, lag in [('GT_lag1_week_end',gt_lag),('claims_lag2_week_end',claims_lag)]:
            known = d[col].notna()
            require((d.loc[known,'week_end']-d.loc[known,col]).eq(pd.Timedelta(weeks=lag)).all(), f'Incorrect dates: {col}')
            require(d.loc[known,col].lt(d.loc[known,'forecast_origin_nominal']).all(), f'Source week not before nominal origin: {col}')
        d['forecast_eligible'] = d['sample'].isin(['train','test']) & d[['GT_lag1','log_claims_lag2','log_claims']].notna().all(axis=1)
        d['forecast_exclusion_reason'] = np.select([d['sample'].eq('boundary'), ~d.forecast_eligible], ['boundary_context_only','insufficient_within_group_lag_history'], default='')
        d.to_csv(OUT/f'master_dataset_{run}.csv', index=False)
        # Whitelist predictors and targets to prevent accidental use of contemporaneous GT.
        cols = ['state','period','gt_download','sample','week_start','week_end','forecast_origin_nominal','GT_lag1_week_end','claims_lag2_week_end','GT_lag1','log_claims_lag2','log_claims','claims']
        model = d.loc[d.forecast_eligible,cols].copy().rename(columns={'log_claims':'target_log_claims','claims':'target_claims'})
        require(model.notna().all().all(), 'Missing value in model table')
        require(not model.duplicated(KEYS).any(), 'Duplicate model keys')
        model.to_csv(OUT/f'model_ready_{run}.csv',index=False)
        tables[run]=model
        for (state,period),g in d.groupby(['state','period']):
            kept=g[g.forecast_eligible]
            counts=kept['sample'].value_counts()
            require(counts.get('train',0)==155 and counts.get('test',0)==53, 'Unexpected forecast sample counts')
            audits.append(dict(run=run,state=state,period=period,master_rows=len(g),boundary_context=int(g['sample'].eq('boundary').sum()),formal_rows=int(g['sample'].ne('boundary').sum()),excluded_formal_lag_history=int((g['sample'].ne('boundary')&~g.forecast_eligible).sum()),model_rows=len(kept),train_rows=int(counts['train']),test_rows=int(counts['test']),missing_model_values=int(kept[['GT_lag1','log_claims_lag2','log_claims']].isna().sum().sum()),first_target_week_end=kept.week_end.min(),last_target_week_end=kept.week_end.max()))
    # Repeat Trends downloads must use identical target observations and splits.
    a,b=tables['main'],tables['robustness']
    invariant=[c for c in a.columns if c not in ['gt_download','GT_lag1']]
    require(a[invariant].equals(b[invariant]), 'Main and robustness targets or dates differ')
    pd.DataFrame(audits).to_csv(RES/'forecast_alignment_audit.csv',index=False)
    print('Forecast tables: 1,248 eligible rows per download (930 train, 318 test); nominal origin only.')

def main(trends_only=False):
    OUT.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    frames,audit=trends_data(); audit.to_csv(RES/'trends_audit.csv',index=False)
    for run,d in frames.items(): d.to_csv(OUT/f'trends_aligned_{run}.csv',index=False)
    comp=frames['main'].merge(frames['robustness'],on=KEYS,validate='one_to_one',suffixes=('_main','_robustness'))
    rows=[]
    for (s,p),g in comp.groupby(['state','period']):
        f=g[g.sample_main!='boundary']
        rows.append(dict(state=s,period=p,n_all=len(g),correlation_all=g.GT_main.corr(g.GT_robustness),n_formal=len(f),correlation_formal=f.GT_main.corr(f.GT_robustness),mean_absolute_difference_formal=(f.GT_main-f.GT_robustness).abs().mean()))
    pd.DataFrame(rows).to_csv(RES/'trends_download_comparison.csv',index=False)
    eda(frames,'trends',['GT'])
    if trends_only:
        print('Trends preparation and EDA complete. Claims not downloaded or merged.'); return
    claims=get_claims(); merged=merge_claims(frames,claims)
    finalize_forecasts(merged)
    eda(merged,'combined',['claims','log_claims','GT'])
    overview(merged['main'])
    print('Reference-week datasets, EDA and forecast-aligned model tables complete.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--trends-only',action='store_true'); args=parser.parse_args(); main(args.trends_only)
