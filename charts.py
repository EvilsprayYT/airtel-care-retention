import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def chart_city_bar(tickets):
 d=tickets.copy(); d['resolution_hours']=pd.to_numeric(d.resolution_hours,errors='coerce'); d=d[d.city.isin(['Bengaluru','Delhi','Hyderabad','Mumbai'])]; m=d.groupby('city').resolution_hours.mean(); fig,ax=plt.subplots(); ax.bar(m.index,m.values); ax.set_ylim(bottom=0); ax.set_title(f'Metro mean resolution: {m.mean():.1f} hours'); ax.set_ylabel('Mean resolution hours'); return fig
def chart_resolution_hist(tickets):
 x=pd.to_numeric(tickets.resolution_hours,errors='coerce').dropna(); fig,ax=plt.subplots(); ax.hist(x,bins=30); ax.set_title(f'Resolution distribution: median {x.median():.1f} hours'); ax.set_xlabel('Hours'); return fig
def chart_corr_heatmap(features):
 d=features.copy(); d=d.select_dtypes('number').corr(); fig,ax=plt.subplots(); im=ax.imshow(d.values,aspect='auto',vmin=-1,vmax=1); ax.set_xticks(range(len(d.columns))); ax.set_xticklabels(d.columns,rotation=90,fontsize=6); ax.set_yticks(range(len(d.columns))); ax.set_yticklabels(d.columns,fontsize=6); ax.set_title(f'Feature correlations: {len(d.columns)} numeric fields'); fig.colorbar(im,ax=ax); return fig
