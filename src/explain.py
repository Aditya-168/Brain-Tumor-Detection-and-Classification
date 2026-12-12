"""Grad-CAM++ layer analysis. Attention maps are not clinical segmentation."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2
from skimage.feature import graycomatrix, graycoprops
from .pipeline import transform, CLASSES, meta_probs


def cam_map(model, x, target, layer):
    """Grad-CAM++ weighting of positive gradients, with spatial normalization."""
    activations = []
    hook = layer.register_forward_hook(lambda m, i, o: activations.append(o))
    try:
        with torch.enable_grad():
            inp = x.detach().requires_grad_(True)
            logits = model(inp)
            a = activations[0]
            g, = torch.autograd.grad(logits[0, target], a)
            a, g = a.detach(), g.detach()
            g2 = g.square(); g3 = g2*g
            denom = 2*g2 + a.sum((2,3),keepdim=True)*g3
            alpha = torch.where(g != 0, g2/(denom+1e-7), 0)
            weights = (alpha*g.relu()).sum((2,3),keepdim=True)
            cam = (weights*a).sum(1,keepdim=True).relu()
            cam = F.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
            cam = cam - cam.min(); cam = cam / cam.max().clamp_min(1e-8)
            return cam.cpu().numpy(), float(a.abs().mean().cpu())
    finally:
        hook.remove()


def scores(cam, activation):
    fraction = float((cam>.5).mean())
    return {'strength':float(cam.mean()),'focus':float(cam.max()-cam.mean()),
            'area_pct':fraction*100,'tfs':fraction,'activation':activation}


def overlay(rgb, cam):
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(cam,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb,.55,heat,.45,0), heat


def explain_resnet(model,image,device,class_index,layer=4):
    if class_index not in range(4) or layer not in range(1,5): raise ValueError('Invalid target')
    image=image.convert('RGB').resize((224,224)); rgb=np.asarray(image)
    cam,_=cam_map(model,transform()(image).unsqueeze(0).to(device),class_index,getattr(model,f'layer{layer}')[-1])
    return Image.fromarray(overlay(rgb,cam)[0])


def entropy(prob):
    p=np.asarray(prob,dtype=float)
    return -(p*np.log(np.clip(p,1e-12,1))).sum(axis=-1)


def predict(eff,res,meta,x):
    with torch.no_grad():
        e=eff(x).softmax(1).cpu().numpy(); r=res(x).softmax(1).cpu().numpy()
    return e[0],r[0],meta_probs(np.concatenate([e,r],axis=1),meta)[0]


def analyze_image(eff,res,meta,image,device):
    image=image.convert('RGB').resize((224,224)); rgb=np.array(image)
    x=transform()(image).unsqueeze(0).to(device)
    e,r,p=predict(eff,res,meta,x); order=np.argsort(p)[::-1]
    eidx,ridx,pidx=map(int,[e.argmax(),r.argmax(),p.argmax()])
    layers={'resnet':{f'Layer{i}':getattr(res,f'layer{i}')[-1] for i in range(1,5)},
            'efficientnet':{f'Block{i}':eff.features[i] for i in (1,3,6,8)}}
    all_scores={}; maps={}; layer_images={}
    for name, model,target in [('resnet',res,ridx),('efficientnet',eff,eidx)]:
        all_scores[name]={}; maps[name]={}
        for label,layer in layers[name].items():
            cam,act=cam_map(model,x,target,layer); maps[name][label]=cam
            all_scores[name][label]=scores(cam,act)
            layer_images[f'{name}_{label}']=overlay(rgb,cam)[0]
    best=max(all_scores['resnet'],key=lambda k:all_scores['resnet'][k]['focus'])
    cam=maps['resnet'][best]; over,heat=overlay(rgb,cam)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    edges=cv2.Canny(clahe,50,150)
    enhanced=cv2.addWeighted(clahe,.8,cv2.GaussianBlur(edges,(3,3),0),.2,0)
    mask=np.uint8(cam>.4)*255; contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    box=rgb.copy(); roi=gray
    if contours:
        a,b,w,h=cv2.boundingRect(max(contours,key=cv2.contourArea)); roi=gray[b:b+h,a:a+w]
        cv2.rectangle(box,(a,b),(a+w,b+h),(38,230,170),2)
        cv2.drawContours(box,contours,-1,(255,215,70),1)
    glcm=graycomatrix(cv2.resize(roi,(128,128)),[1],[0],levels=256,symmetric=True,normed=True)
    texture={k:float(graycoprops(glcm,k)[0,0]) for k in ('contrast','homogeneity','energy','correlation')}
    left,right=rgb[:,:112].mean(),rgb[:,112:].mean()
    # Research perturbation: zero normalized values where attention is high. Not tissue ablation.
    with torch.no_grad():
        occluded=x.masked_fill(torch.from_numpy(cam>.4).to(device)[None,None],0)
        post=float(res(occluded).softmax(1)[0,ridx].cpu())
    return {'prediction':CLASSES[pidx],'scores':dict(zip(CLASSES,map(float,p))),
        'per_model':{n:{'prediction':CLASSES[int(v.argmax())],'scores':dict(zip(CLASSES,map(float,v)))} for n,v in [('efficientnet',e),('resnet',r),('ensemble',p)]},
        'models_agree':eidx==ridx==pidx,'second_class':CLASSES[int(order[1])], 'confidence_gap':float(p[order[0]]-p[order[1]]),
        'entropy':float(entropy(p)), 'layer_scores':all_scores,'best_layer':best,'attention_target':CLASSES[ridx],
        'attention_coverage_pct':float((mask>0).mean()*100),'half_intensity_ratio':float(min(left,right)/(max(left,right)+1e-8)),
        'texture':texture,'occlusion':{'before':float(r[ridx]),'after':post,'difference':float(r[ridx])-post},
        'images':{'original':rgb,'clahe':clahe,'edges':edges,'enhanced':enhanced,'heatmap':heat,'attention_mask':mask,'attention_box':box,'gradcam':over,**layer_images},
        'notice':'Research only. Scores are not calibrated clinical probabilities. Attention, texture, coverage and occlusion are exploratory model measurements, not diagnosis, grade, tumor size or location.'}
