"""Compare regenerated data to the deposited manuscript tables, including Holm tests."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib

P=Path('publication')
G=Path('generated/tables')
tables=sorted((P/"tables").glob("Table*.csv"))
assert len(tables)==26
def compare(x,y):
    pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1e-9,atol=1e-7)
for file in tables:
    a=pd.read_csv(file)
    b=pd.read_csv(G/file.name)
    if file.name.startswith('TableS1_'):
        # Editorial source annotations are maintained in the publication register.
        compare(a,b)
        assert 'bssnews.net' in file.read_text() and 'dailyinqilab.com' in file.read_text()
    elif file.name.startswith('TableS10_'):
        compare(a[b.columns],b)
        compare(a,pd.read_csv('verification/forecast_multiplicity.csv'))
    else:
        compare(a,b)
    print('PASS',file.name,len(a))
c=pd.read_csv(next(Path('generated/extensions').glob('ext_23*'))).query("scope=='four_crops' and budget_ratio==0.8")
row=c.query("plan=='free' and objective=='gross_margin'").iloc[0]
least=c.query("plan=='least' and objective=='food_energy'").iloc[0]
assert round(row.baseline_gross_margin_billion_Tk,2)==134.36
assert round(row.gross_margin_billion_Tk,2)==125.09 and round(row.gross_margin_pct_of_baseline,1)==93.1
assert round(least.fallow_pct_of_land,1)==18.6
assert round(least.food_energy_pct_of_baseline,1)==82.3
assert len(list((P/'figures').glob('fig*.pdf')))==14
print('PASS 26 CSVs, 14 publication figures, headline results at 0.80')
