"""Reproducible retail analysis with chronological model selection and test."""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from plotly.offline import get_plotlyjs
from html import escape
COLS=['Order ID','Order Date','Region','Category','Product Name','Sales','Quantity','Discount','Profit']

def clean(raw):
    if not set(COLS)<=set(raw): raise ValueError('Required Superstore columns missing: '+str(set(COLS)-set(raw)))
    df=raw.copy(); df['Order Date']=pd.to_datetime(df['Order Date'],errors='coerce')
    for c in ['Sales','Quantity','Discount','Profit']: df[c]=pd.to_numeric(df[c],errors='coerce')
    for c in ['Order ID','Region','Category','Product Name']: df[c]=df[c].astype('string').str.strip().replace('',pd.NA)
    valid=df[COLS].notna().all(axis=1)&np.isfinite(df[['Sales','Quantity','Discount','Profit']]).all(axis=1)&(df.Sales>=0)&(df.Quantity>0)&(df.Discount.between(0,1))
    df=df.loc[valid].copy(); n=len(df); dup=int(df.duplicated().sum()); df=df.drop_duplicates().copy()
    if df.empty: raise ValueError('No valid sales records')
    q1,q3=df.Sales.quantile([.25,.75]); df['SalesOutlier']=df.Sales>q3+1.5*(q3-q1); df['Year']=df['Order Date'].dt.year; df['Month']=df['Order Date'].dt.strftime('%Y-%m')
    return df,dict(raw_rows=len(raw),invalid_removed=len(raw)-n,duplicates_removed=dup,clean_rows=len(df),iqr_high_sales_retained=int(df.SalesOutlier.sum()))

def monthly(df):
    s=df.set_index('Order Date').Sales.resample('MS').sum();
    if len(s)<36 or (s<=0).any(): raise ValueError('Need at least 36 consecutive months with positive sales; investigate missing months')
    return s

def forecast(s,method,h=3):
    a=np.asarray(s,dtype=float)
    if method=='Seasonal naive': return a[-12:-12+h].copy()
    if method=='Holt-Winters': return np.maximum(0,np.asarray(ExponentialSmoothing(a,trend='add',seasonal='add',seasonal_periods=12,initialization_method='estimated').fit().forecast(h)))
    if method=='Trend + seasonality':
        def design(t): return np.column_stack([np.ones(len(t)),t,*[(t%12==m).astype(float) for m in range(1,12)]])
        coef=np.linalg.lstsq(design(np.arange(len(a))),a,rcond=None)[0]; return np.maximum(0,design(np.arange(len(a),len(a)+h))@coef)
    raise ValueError('Unknown forecast model')

def mape(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if (y<=0).any() or y.shape!=p.shape: raise ValueError('MAPE needs positive actuals and matching shapes')
    return float(np.mean(np.abs((y-p)/y))*100)

def evaluate(s):
    methods=['Seasonal naive','Holt-Winters','Trend + seasonality']; rows=[]
    # Final three months never used in model selection. Expanding quarterly origins.
    for method in methods:
        for end in range(len(s)-12,len(s)-3,3): rows.append({'model':method,'validation_start':str(s.index[end].date()),'mape':mape(s.iloc[end:end+3],forecast(s.iloc[:end],method))})
    val=pd.DataFrame(rows); best=val.groupby('model').mape.mean().idxmin(); pred=forecast(s.iloc[:-3],best); test=pd.DataFrame({'month':s.index[-3:].strftime('%Y-%m'),'actual':s.iloc[-3:].values,'predicted':pred}); future=pd.DataFrame({'month':pd.date_range(s.index[-1]+pd.offsets.MonthBegin(),periods=3,freq='MS').strftime('%Y-%m'),'forecast':forecast(s,best)})
    return best,val,test,future

def dashboard(df,s,future,mode,out):
    # Store only aggregate groups, not individual customer/transaction records.
    groups=df.groupby(['Year','Month','Region','Category','Product Name'],as_index=False).agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Quantity=('Quantity','sum'))
    records=groups.to_json(orient='records').replace('</','<\\/')
    future_json=future.to_json(orient='records'); js=get_plotlyjs()
    page='''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Retail sales dashboard</title><style>body{font:16px system-ui;margin:0;background:#f2f5f8;color:#163047}main{max-width:1200px;margin:auto;padding:24px}h1{margin-bottom:5px}.filters,.kpis,.grid{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}.filters label{display:grid;gap:5px}select{padding:8px}.kpis div,.panel{background:white;border:1px solid #dce3e9;border-radius:8px;padding:16px;flex:1;min-width:180px}.kpis strong{display:block;font-size:26px}.grid .panel{min-width:300px}.note{font-size:14px;color:#486074}#trend,#regions,#products,#forecast{height:310px}</style></head><body><main><h1>Retail sales performance</h1><p class="note">DATA_MODE | Historical performance and next-quarter forecast</p><div class="filters"><label>Year<select id="year"></select></label><label>Region<select id="region"></select></label><label>Category<select id="category"></select></label></div><div class="kpis"><div>Sales<strong id="sales"></strong></div><div>Profit<strong id="profit"></strong></div><div>Units<strong id="units"></strong></div><div>Profit margin<strong id="margin"></strong></div></div><div class="panel"><div id="trend"></div></div><div class="grid"><div class="panel"><div id="regions"></div></div><div class="panel"><div id="products"></div></div></div><div class="panel"><div id="forecast"></div><p class="note">Forecast is for all stores combined and is not affected by dashboard filters. Point estimates only; not guaranteed revenue.</p></div></main><script>__PLOTLY__</script><script>const rows=__DATA__, future=__FUTURE__;const $=id=>document.getElementById(id);const money=x=>x.toLocaleString('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0});function fill(id,key){let sel=$(id);sel.add(new Option('All','All'));[...new Set(rows.map(r=>String(r[key])))].sort().forEach(x=>sel.add(new Option(x,x)));sel.onchange=draw}fill('year','Year');fill('region','Region');fill('category','Category');function group(rs,key){let m=new Map();rs.forEach(r=>m.set(r[key],(m.get(r[key])||0)+r.Sales));return [...m.entries()]}function plot(id,data,title){Plotly.react(id,data,{title:{text:title,font:{size:17}},margin:{t:45,l:65,r:20,b:60},paper_bgcolor:'white',font:{family:'Arial'},autosize:true},{responsive:true,displaylogo:false})}function draw(){let rs=rows.filter(r=>[['year','Year'],['region','Region'],['category','Category']].every(([id,k])=>$(id).value==='All'||$(id).value===String(r[k])));let sum=k=>rs.reduce((a,r)=>a+r[k],0);$('sales').textContent=money(sum('Sales'));$('profit').textContent=money(sum('Profit'));$('units').textContent=sum('Quantity').toLocaleString();$('margin').textContent=sum('Sales')?(100*sum('Profit')/sum('Sales')).toFixed(1)+'%':'N/A';let mo=group(rs,'Month').sort(), reg=group(rs,'Region'), prod=group(rs,'Product Name').sort((a,b)=>b[1]-a[1]).slice(0,10);plot('trend',[{x:mo.map(x=>x[0]),y:mo.map(x=>x[1]),type:'scatter',mode:'lines+markers'}],'Monthly sales (USD)');plot('regions',[{x:reg.map(x=>x[0]),y:reg.map(x=>x[1]),type:'bar'}],'Sales by region');plot('products',[{x:prod.map(x=>x[0]),y:prod.map(x=>x[1]),type:'bar'}],'Top products by sales');}draw();let hist=group(rows,'Month').sort();plot('forecast',[{x:hist.map(x=>x[0]),y:hist.map(x=>x[1]),name:'Actual',type:'scatter'},{x:future.map(x=>x.month),y:future.map(x=>x.forecast),name:'Forecast',type:'scatter',mode:'lines+markers',line:{dash:'dash'}}],'All-store next-quarter forecast (USD)');</script></body></html>'''
    out.write_text(page.replace('DATA_MODE',escape(mode)).replace('__PLOTLY__',js).replace('__DATA__',records).replace('__FUTURE__',future_json),encoding='utf-8')

def run(paths,mode,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); raw=pd.concat([pd.read_csv(p,encoding='latin1') for p in paths],ignore_index=True); df,log=clean(raw); s=monthly(df); best,val,test,future=evaluate(s)
    metrics={**log,'mode':mode,'start':str(s.index[0].date()),'end':str(s.index[-1].date()),'months':len(s),'sales':float(df.Sales.sum()),'profit':float(df.Profit.sum()),'orders':int(df['Order ID'].nunique()),'units':int(df.Quantity.sum()),'margin_pct':float(df.Profit.sum()/df.Sales.sum()*100),'best_model':best,'validation_mape':float(val.groupby('model').mape.mean().loc[best]),'test_mape':mape(test.actual,test.predicted),'test_mae':float(np.mean(abs(test.actual-test.predicted))),'forecast_total':float(future.forecast.sum()),'forecast_months':future.to_dict('records'),'top_region':str(df.groupby('Region').Sales.sum().idxmax()),'top_category':str(df.groupby('Category').Sales.sum().idxmax())}
    df.to_csv(out/'cleaned_sales.csv',index=False); val.to_csv(out/'validation_scores.csv',index=False); test.to_csv(out/'test_forecast.csv',index=False); future.to_csv(out/'next_quarter_forecast.csv',index=False); s.to_csv(out/'monthly_sales.csv'); (out/'metrics.json').write_text(json.dumps(metrics,indent=2));
    with sqlite3.connect(out/'sales.sqlite') as conn:
        df[['Year','Month','Region','Category','Product Name','Sales','Profit','Quantity']].rename(columns={'Product Name':'Product'}).to_sql('sales',conn,index=False,if_exists='replace'); pd.read_sql_query('SELECT Region, SUM(Sales) AS sales, SUM(Profit) AS profit FROM sales GROUP BY Region ORDER BY sales DESC',conn).to_csv(out/'region_summary.csv',index=False)
    def save(name): plt.tight_layout(); plt.savefig(out/name,dpi=130,bbox_inches='tight'); plt.close()
    plt.figure(figsize=(9,3.6)); s.plot(); plt.title('Monthly sales | '+mode); plt.ylabel('USD'); save('01_monthly_sales.png')
    for col,n in [('Region','02_region_sales.png'),('Category','03_category_sales.png')]:
        plt.figure(figsize=(6,3.4)); df.groupby(col).Sales.sum().sort_values().plot.barh(); plt.title('Sales by '+col.lower()); plt.xlabel('USD'); save(n)
    plt.figure(figsize=(7,3.5)); val.groupby('model').mape.mean().sort_values().plot.barh(); plt.xlabel('Validation MAPE (%)'); plt.title('Rolling-origin model comparison'); save('04_model_comparison.png')
    plt.figure(figsize=(7,3.5)); plt.plot(test.month,test.actual,'o-',label='Actual'); plt.plot(test.month,test.predicted,'o--',label='Predicted'); plt.ylabel('USD'); plt.legend(); plt.title(f'Held-out quarter | MAPE {metrics["test_mape"]:.2f}%'); save('05_test_forecast.png')
    plt.figure(figsize=(9,3.6)); plt.plot(s.index,s.values,label='Historical'); plt.plot(pd.to_datetime(future.month),future.forecast,'o--',label='Forecast'); plt.ylabel('USD'); plt.legend(); plt.title('Next quarter forecast | '+mode); save('06_next_quarter.png')
    dashboard(df,s,future,mode,out/'dashboard.html')
    (out/'insights.md').write_text(f'# Results ({mode})\n\n- {len(df):,} valid transaction lines; {log["invalid_removed"]} invalid and {log["duplicates_removed"]} duplicate records removed.\n- Total sales ${metrics["sales"]:,.2f}; profit ${metrics["profit"]:,.2f}; margin {metrics["margin_pct"]:.2f}%.\n- Highest sales region: {metrics["top_region"]}; category: {metrics["top_category"]}.\n- {best} selected by rolling validation MAPE {metrics["validation_mape"]:.2f}%.\n- Held-out quarter MAPE {metrics["test_mape"]:.2f}%; MAE ${metrics["test_mae"]:,.2f}.\n- Forecast next quarter total ${metrics["forecast_total"]:,.2f}; point estimates, not guaranteed results.\n- Demo results are fictional and not evidence of actual retail performance.\n')
    return metrics
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--input',nargs='+'); a=p.parse_args(); paths=sorted(Path('data/demo').glob('*.csv')) if a.demo else a.input
    if not paths: p.error('Use --demo or --input path/to/Superstore.csv [more files]')
    print(json.dumps(run(paths,'Synthetic demo' if a.demo else 'User supplied retail data',Path('outputs/demo' if a.demo else 'outputs/real')),indent=2))
