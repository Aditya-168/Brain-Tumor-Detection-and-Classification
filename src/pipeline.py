"""Original EfficientNet-B0 / ResNet-50 probability stacking, refactored for local use."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights, resnet50, ResNet50_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

CLASSES = ['glioma','meningioma','notumor','pituitary']
MEAN = [0.1887]*3
STD = [0.2001]*3
WEIGHTS = [0.8793,1.2486,0.8546,1.1207]
FILENAMES = {'efficientnet':'brain_tumor_best_efficientnet.pth','resnet':'brain_tumor_resnet50_final.pth'}


def transform(training=False):
    ops = [transforms.Resize((224,224))]
    if training: ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])


def build_model(name, pretrained=False):
    if name == 'efficientnet':
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features,4)
    elif name == 'resnet':
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features,4)
    else: raise ValueError('Unknown architecture')
    return model


def make_loaders(root, batch_size=32, workers=0):
    root = Path(root)
    sets = {s:datasets.ImageFolder(root/s, transform=transform(s=='train')) for s in ('train','val','test')}
    for s, dataset in sets.items():
        if dataset.classes != CLASSES: raise ValueError(f'{s}: unexpected class mapping {dataset.classes}')
    loaders = {s:DataLoader(ds,batch_size=batch_size,shuffle=(s=='train'),num_workers=workers,
                             pin_memory=torch.cuda.is_available()) for s,ds in sets.items()}
    return sets,loaders


def train_model(name, loaders, model_dir, device, epochs=15, pretrained=True):
    if epochs < 1: raise ValueError('epochs must be positive')
    model_dir=Path(model_dir); model_dir.mkdir(parents=True,exist_ok=True)
    model = build_model(name,pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(WEIGHTS,device=device))
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
    best = -1.0
    path = model_dir/FILENAMES[name]
    for epoch in range(epochs):
        model.train(); total=correct=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(); logits=model(x); loss=criterion(logits,y); loss.backward(); optimizer.step()
            total+=y.numel(); correct+=(logits.argmax(1)==y).sum().item()
        model.eval(); n=c=0
        with torch.inference_mode():
            for x,y in loaders['val']:
                y=y.to(device); pred=model(x.to(device)).argmax(1); n+=y.numel(); c+=(pred==y).sum().item()
        val=c/n
        if val>best:
            best=val
            torch.save({'model_state_dict':model.state_dict(),'class_names':CLASSES,'mean':MEAN,'std':STD},path)
        print(f'{name} epoch {epoch+1}/{epochs}: train={correct/total:.4f}, validation={val:.4f}')
    return load_model(name,model_dir,device)


def load_model(name, model_dir, device):
    checkpoint=torch.load(Path(model_dir)/FILENAMES[name],map_location='cpu',weights_only=True)
    if not isinstance(checkpoint,dict) or not {'model_state_dict','class_names','mean','std'}.issubset(checkpoint):
        raise ValueError('Expected a checkpoint with model and preprocessing metadata; see models/README.md.')
    if list(checkpoint['class_names'])!=CLASSES or list(checkpoint['mean'])!=MEAN or list(checkpoint['std'])!=STD:
        raise ValueError('Checkpoint preprocessing or class order mismatch.')
    model=build_model(name); model.load_state_dict(checkpoint['model_state_dict']); return model.to(device).eval()


def collect_features(eff,res,loader,device):
    features=[]; labels=[]
    eff.eval();res.eval()
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device)
            features.append(torch.cat([eff(x).softmax(1),res(x).softmax(1)],dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.vstack(features),np.concatenate(labels)


def fit_meta(features,labels,path):
    meta=LogisticRegression(max_iter=1000).fit(features,labels)
    if meta.classes_.tolist()!=list(range(4)): raise ValueError('Expected all four validation labels.')
    payload={'classes':meta.classes_.tolist(),'coef':meta.coef_.tolist(),'intercept':meta.intercept_.tolist(), 'feature_order':['efficientnet','resnet']}
    Path(path).write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return payload


def meta_probs(features,meta):
    coef=np.asarray(meta['coef'],dtype=float); bias=np.asarray(meta['intercept'],dtype=float)
    if coef.shape!=(4,8) or bias.shape!=(4,) or meta['classes']!=list(range(4)) or meta['feature_order']!=['efficientnet','resnet'] or not np.isfinite(coef).all() or not np.isfinite(bias).all():
        raise ValueError('Invalid stacking metadata')
    features=np.asarray(features,dtype=float)
    if features.ndim!=2 or features.shape[1]!=8 or not np.isfinite(features).all():
        raise ValueError('Expected finite eight-column stacking features.')
    logits=features@coef.T+bias
    if not np.isfinite(logits).all(): raise ValueError('Non-finite stacking logits.')
    exp=np.exp(logits-logits.max(axis=1,keepdims=True));return exp/exp.sum(axis=1,keepdims=True)


def evaluate(features,labels,meta,paths=None):
    result={}
    for name,prob in [('efficientnet',features[:,:4]),('resnet',features[:,4:]),('ensemble',meta_probs(features,meta))]:
        pred=prob.argmax(1)
        result[name]={'accuracy':float(accuracy_score(labels,pred)), 'classification_report':classification_report(labels,pred,labels=list(range(4)),target_names=CLASSES,output_dict=True,zero_division=0), 'confusion_matrix':confusion_matrix(labels,pred,labels=list(range(4))).tolist()}
        if len(set(labels))==4: result[name]['macro_auc']=float(roc_auc_score(labels,prob,multi_class='ovr',average='macro',labels=list(range(4))))
    if paths is not None:
        source=np.array([Path(p).name.lower().split('_',1)[0] for p in paths]); prob=meta_probs(features,meta)
        if len(source)!=len(labels): raise ValueError('Source paths and labels do not align.')
        source=np.where(np.isin(source,['kaggle','brisc','mendeley']),source,'unknown')
        result['by_source']={}
        for name in ('kaggle','brisc','mendeley','unknown'):
            mask=source==name
            if mask.any():
                result['by_source'][name]={'count':int(mask.sum()),'accuracy':float(accuracy_score(labels[mask],prob[mask].argmax(1)))}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--models',type=Path,default=Path('models'));p.add_argument('--results',type=Path,default=Path('results/run'));p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=0);p.add_argument('--reuse-models',action='store_true');args=p.parse_args()
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sets,loaders=make_loaders(args.data,args.batch_size,args.workers)
    args.models.mkdir(parents=True,exist_ok=True);args.results.mkdir(parents=True,exist_ok=True)
    if args.reuse_models:
        eff,res=[load_model(n,args.models,device) for n in FILENAMES]
    else:
        eff,res=[train_model(n,loaders,args.models,device,args.epochs) for n in FILENAMES]
    vf,vl=collect_features(eff,res,loaders['val'],device)
    meta=fit_meta(vf,vl,args.models/'stacking_meta.json')
    tf,tl=collect_features(eff,res,loaders['test'],device)
    metrics=evaluate(tf,tl,meta,[p for p,_ in sets['test'].samples])
    (args.results/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    from .research import save_reports
    save_reports(tf,tl,meta,[p for p,_ in sets['test'].samples],args.results)
    print({n:metrics[n]['accuracy'] for n in FILENAMES.keys() | {'ensemble'}})


if __name__=='__main__':main()
