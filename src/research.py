"""Supplementary evaluation from the original notebook: ROC, sources, coefficients, OOD and latency."""
import json,time,csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,roc_curve,auc
from sklearn.preprocessing import label_binarize
from .pipeline import CLASSES,meta_probs,transform
from .explain import entropy,predict


def source_metrics(features,labels,meta,paths):
    source=np.array([Path(p).name.lower().split('_',1)[0] for p in paths])
    if len(source)!=len(labels): raise ValueError('Source paths and labels do not align.')
    source=np.where(np.isin(source,['kaggle','brisc','mendeley']),source,'unknown')
    probs=meta_probs(features,meta); rows=[]
    for name in ('kaggle','brisc','mendeley','unknown','merged'):
        mask=np.ones(len(labels),dtype=bool) if name=='merged' else source==name
        if not mask.any():continue
        y=labels[mask]; p=probs[mask]
        rows.append({'source':name,'count':int(mask.sum()),'accuracy':float(accuracy_score(y,p.argmax(1))),
            'macro_f1':float(f1_score(y,p.argmax(1),average='macro',zero_division=0)),
            'macro_auc':float(roc_auc_score(y,p,multi_class='ovr',average='macro')) if len(set(y))==4 else None})
    return rows


def benchmark_models(eff,res,meta,device,warmup=10,runs=100):
    x=torch.randn(1,3,224,224,device=device); sync=torch.cuda.synchronize if device.type=='cuda' else lambda:None
    result={}
    with torch.no_grad():
        for name,fn in [('efficientnet',lambda:eff(x)),('resnet',lambda:res(x)),('ensemble',lambda:predict(eff,res,meta,x))]:
            for _ in range(warmup):fn()
            sync(); samples=[]
            for _ in range(runs):
                sync(); start=time.perf_counter();fn();sync();samples.append((time.perf_counter()-start)*1000)
            result[name]={'mean_ms':float(np.mean(samples)),'std_ms':float(np.std(samples)),'hardware':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}
    return result


def entropy_comparison(eff,res,meta,device,test_features,ood_image):
    with Image.open(ood_image) as im:x=transform()(im.convert('RGB')).unsqueeze(0).to(device)
    _,_,p=predict(eff,res,meta,x)
    return {'mri_mean':float(entropy(meta_probs(test_features,meta)).mean()),'other_image':float(entropy(p))}


def save_reports(features,labels,meta,paths,out):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=source_metrics(features,labels,meta,paths)
    with (out/'per_source.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'meta_coefficients.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['class']+[f'{n}_{c}' for n in ('eff','res') for c in CLASSES]+['bias'])
        for c,wts,b in zip(CLASSES,meta['coef'],meta['intercept']):w.writerow([c,*wts,b])
    y=label_binarize(labels,classes=range(4))
    for name,p in [('efficientnet',features[:,:4]),('resnet',features[:,4:]),('ensemble',meta_probs(features,meta))]:
        ConfusionMatrixDisplay.from_predictions(labels,p.argmax(1),labels=range(4),display_labels=CLASSES,cmap='Blues',xticks_rotation=30)
        plt.tight_layout();plt.savefig(out/f'{name}_confusion.png',dpi=150);plt.close()
        fig,ax=plt.subplots(figsize=(6,5))
        for i,c in enumerate(CLASSES):
            if np.unique(y[:,i]).size<2:continue
            x,z,_=roc_curve(y[:,i],p[:,i]);ax.plot(x,z,label=f'{c} ({auc(x,z):.3f})')
        ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{name} ROC');ax.legend();fig.tight_layout();fig.savefig(out/f'{name}_roc.png',dpi=150);plt.close(fig)
    return rows
