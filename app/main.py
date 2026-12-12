"""Local-only research demo. No image persistence or third-party tunnel."""
import base64
import io
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from src.pipeline import CLASSES,load_model,meta_probs,transform
from src.explain import analyze_image

MAX_BYTES=8*1024*1024
Image.MAX_IMAGE_PIXELS=12_000_000
lock=threading.Lock()

@asynccontextmanager
async def lifespan(app):
    models=Path(os.environ.get('MRI_MODEL_DIR','models'))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    app.state.device=device
    app.state.ready=False
    if not all((models/name).is_file() for name in ("brain_tumor_best_efficientnet.pth","brain_tumor_resnet50_final.pth","stacking_meta.json")):
        yield
        return
    app.state.eff=load_model('efficientnet',models,device)
    app.state.res=load_model('resnet',models,device)
    app.state.meta=json.loads((models/'stacking_meta.json').read_text(encoding='utf-8'))
    meta_probs(np.zeros((1,8)),app.state.meta)
    app.state.ready=True
    yield

app=FastAPI(title='MRI research demonstration',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','[::1]'])

@app.middleware('http')
async def local_request_policy(request: Request, call_next):
    origin=request.headers.get('origin')
    expected=f"{request.url.scheme}://{request.headers.get('host','')}"
    if origin and origin!=expected:
        return JSONResponse({'detail':'Cross-origin requests are not allowed.'},status_code=403)
    if request.method=='POST':
        length=request.headers.get('content-length')
        if length is None:
            return JSONResponse({'detail':'Content-Length required.'},status_code=411)
        try:
            if not 0<=int(length)<=MAX_BYTES+65536:
                return JSONResponse({'detail':'Request exceeds size limit.'},status_code=413)
        except ValueError:
            return JSONResponse({'detail':'Invalid Content-Length.'},status_code=400)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['Content-Security-Policy']="default-src 'none'; img-src data: blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    return response

@app.get('/',response_class=HTMLResponse)
def home():
    return (Path(__file__).with_name('index.html')).read_text(encoding='utf-8')


def inference(raw):
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ('PNG','JPEG') or img.width*img.height>Image.MAX_IMAGE_PIXELS:
                raise ValueError('Unsupported image format or dimensions')
            image=img.convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400,'Provide a valid PNG or JPEG image within the size limits.') from exc
    state=app.state
    with lock:
        result=analyze_image(state.eff,state.res,state.meta,image,state.device)
    images={}
    for name,array in result['images'].items():
        buf=io.BytesIO();Image.fromarray(array).save(buf,format='PNG')
        images[name]=base64.b64encode(buf.getvalue()).decode('ascii')
    result['images']=images
    return result

@app.get('/status')
def status():
    return {'models_ready':app.state.ready}

@app.post('/analyze')
async def analyze(file:UploadFile=File(...)):
    if not app.state.ready:
        await file.close()
        raise HTTPException(503,'Model artifacts are missing. Follow the README to train or install trusted weights, then restart.')
    try: raw=await file.read(MAX_BYTES+1)
    finally: await file.close()
    if len(raw)>MAX_BYTES: raise HTTPException(413,'Image exceeds 8 MiB.')
    return await run_in_threadpool(inference,raw)
