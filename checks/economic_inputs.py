import pandas as pd
from pathlib import Path
from statistics import mean
rows=[]
def record(name,nominal,index,actual,period):
    new=nominal*143.05/index
    rows.append([name,period,nominal,index,143.05,new,actual,new-actual])
    assert abs(actual-new)<0.000001,(name,actual,new)
def read(folder,name,key):
    return pd.read_csv(Path(folder)/(name+'.csv')).set_index(key)
o,c=[read(d,'crop_economics_scenarios',['crop','item']) for d in ['source_inputs_original','inputs']]
monthly=[133.50,133.08,133.858,136.83,140.06]
for crop,n in [('Boro Rice',5),('Wheat',4)]:
    k=(crop,'price_procurement')
    record(crop+' procurement',o.loc[k,'value'],mean(monthly[:n]),c.loc[k,'value'],'Apr–Aug 2025' if n==5 else 'Apr–Jul 2025')
record('Wheat cost (37.32 kg/maund)',40930/(38*37.32),131.62,c.loc[('Wheat','cost'),'value'],'FY2024-25 assumed')
o,c=[read(d,'irrigation_charge_references','item') for d in ['source_inputs_original','inputs']]
for k in o.index:
    year=c.loc[k,'period'].split('source period ')[-1].strip(')')
    index={'FY2017-18':245.22,'FY2013-14':195.08,'FY2020-21':288.44,'FY2015-16':219.86,'FY2016-17':231.82}[year]
    for side in ['low','high']:
        record(k+' '+side,o.loc[k,side],100*index/306.18,c.loc[k,side],year)
pd.DataFrame(rows,columns=['item','period','nominal_Tk','source_CPI','target_CPI','calculated_Tk','model_Tk','difference_Tk']).to_csv('verification/single_CPI_check.csv',index=False)
print(len(rows),'single CPI checks passed')
