"""Create fictional sales records; not actual retail transactions."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate(root=Path('data/demo')):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42); rows=[]; i=0
    products={'Furniture':['Chairs','Tables','Bookcases'],'Technology':['Phones','Accessories','Monitors'],'Office Supplies':['Paper','Binders','Storage']}
    for t,month in enumerate(pd.date_range('2021-01-01','2024-12-01',freq='MS')):
        seasonal=[.85,.78,.92,.94,1,1.03,.96,1.05,1.10,1.17,1.35,1.48][month.month-1]
        for _ in range(130+int(t*1.7)):
            i+=1; region=rng.choice(['West','East','Central','South'],p=[.32,.28,.23,.17]); cat=rng.choice(list(products),p=[.30,.33,.37]); product=rng.choice(products[cat]); qty=int(rng.integers(1,6)); price={'Furniture':110,'Technology':140,'Office Supplies':35}[cat]; discount=float(rng.choice([0,.1,.2,.3],p=[.45,.3,.2,.05])); sales=round(qty*price*rng.lognormal(0,.35)*seasonal*(1-discount),2); profit=round(sales*(.28-discount*1.2+rng.normal(0,.06)),2)
            rows.append([i,f'DEMO-{i:06d}',month+pd.Timedelta(days=int(rng.integers(0,month.days_in_month))),region,cat,product,sales,qty,discount,profit])
    df=pd.DataFrame(rows,columns=['Row ID','Order ID','Order Date','Region','Category','Product Name','Sales','Quantity','Discount','Profit']); df=pd.concat([df,df.iloc[:2],df.iloc[:1].assign(**{'Row ID':-1,'Sales':-5})],ignore_index=True)
    for year,part in df.groupby(df['Order Date'].dt.year): part.to_csv(root/f'sales_{year}.csv',index=False)
if __name__=='__main__': generate()
