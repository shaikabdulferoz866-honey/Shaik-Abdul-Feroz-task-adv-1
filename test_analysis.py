import unittest
import numpy as np
import pandas as pd
from analysis import clean, monthly, forecast, mape, evaluate
class TestAnalysis(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({'Order ID':['1','2'],'Order Date':['2024-01-01','2024-01-02'],'Region':['West','East'],'Category':['Technology','Furniture'],'Product Name':['Phone','Chair'],'Sales':[100,50],'Quantity':[1,1],'Discount':[0,.1],'Profit':[20,5]})
    def test_duplicates(self):
        df,log=clean(pd.concat([self.sample(),self.sample()])); self.assertEqual(len(df),2); self.assertEqual(log['duplicates_removed'],2)
    def test_invalid(self):
        df,log=clean(pd.concat([self.sample(),self.sample().assign(Sales=-1)])); self.assertEqual(log['invalid_removed'],2)
    def test_missing_columns(self):
        with self.assertRaises(ValueError): clean(self.sample().drop(columns='Sales'))
    def test_short_series(self):
        df,_=clean(self.sample())
        with self.assertRaises(ValueError): monthly(df)
    def test_mape(self): self.assertAlmostEqual(mape([100,200],[90,220]),10)
    def test_mape_zero(self):
        with self.assertRaises(ValueError): mape([0],[1])
    def test_seasonal_naive(self): np.testing.assert_array_equal(forecast(np.arange(36),'Seasonal naive'),[24,25,26])
    def test_chronological_evaluation(self):
        s=pd.Series(100+np.arange(48)*2+np.tile(np.arange(12),4),index=pd.date_range('2021-01-01',periods=48,freq='MS')); best,val,test,future=evaluate(s); self.assertEqual(len(val),9); self.assertEqual(test.month.tolist(),['2024-10','2024-11','2024-12']); self.assertEqual(future.month.tolist(),['2025-01','2025-02','2025-03']); self.assertTrue((pd.to_datetime(val.validation_start)<pd.Timestamp('2024-10-01')).all())
if __name__=='__main__': unittest.main()
