import os, io, hashlib, json, base64, asyncio
from pathlib import Path
from PIL import Image
from fontTools.ttLib import TTFont
from starlette.applications import Starlette
from starlette.responses import JSONResponse, HTMLResponse, FileResponse
from starlette.routing import Route
import engine as e

e.torch.set_num_threads(1)
e.cv2.setNumThreads(1)
Image.MAX_IMAGE_PIXELS=5000000
if 'MODEL_PATH' not in os.environ:
    from huggingface_hub import hf_hub_download
    os.environ['MODEL_PATH']=hf_hub_download(repo_id='Elifyyn/harf-model',filename='font_generator.pth',token=os.environ['HF_TOKEN'])
model=e.load_model()
def encode(data):
    return base64.b64encode(data).decode('ascii')

def render(payload,options,fixes):
    if not all(isinstance(v,dict) for v in (payload,options,fixes)) or set(payload)!=set("ABCD") or not set(fixes)<=set(e.EXPORT):
        raise ValueError()
    size=int(options.get("size",170))
    if not 100<=size<=206: raise ValueError()
    weight,angle,spacing=[int(options.get(k,0)) for k in ("stroke","angle","spacing")]
    if not (-1<=weight<=3 and -10<=angle<=15 and 0<=spacing<=150): raise ValueError()
    name_input=options.get("family","")
    if not isinstance(name_input,str) or len(name_input)>28: raise ValueError()
    family=" ".join("".join(c for c in name_input if c.isalnum() or c==" ").split())
    files={c:io.BytesIO(base64.b64decode(payload[c],validate=True)) for c in 'ABCD'}
    corrections={c:io.BytesIO(base64.b64decode(v,validate=True)) for c,v in fixes.items()}
    for f in [*files.values(),*corrections.values()]:
        im=Image.open(f)
        if max(im.size)>2000 or im.format not in ('JPEG','PNG'):
            raise ValueError('Görsel biçimi veya boyutu uygun değil.')
        f.seek(0)
    results=e.generate_alphabet(model,files,size,"Single" if options.get("single") else ("Fast" if options.get("mode")!="quality" else "Automatic"),
                                bool(options.get("weight",True)),bool(options.get("keep",True)),bool(options.get("personal",True)))
    for c in e.EXPORT:
        if c not in corrections:
            if c in e.TR_BASE: results.append(e.accent(results[e.characters.index(e.TR_BASE[c])],c))
            continue
        f=corrections[c]
        sample=e.preprocess_uploaded_image(f,size=size)
        if e.np.ptp(sample)==0: raise ValueError()
        if c in e.TR_BASE: results.append(None)
        results[e.EXPORT.index(c)]=e.np.where(sample<0,0,255).astype(e.np.uint8)
    results=[e.customize(a,weight,angle) for a in results]
    font=TTFont(io.BytesIO(e.create_ttf_font_bytes(results,spacing)))
    # Exclude timestamps and names from the persistent design identifier.
    signature=hashlib.sha256(font.getTableData('glyf')+font.getTableData('hmtx')).hexdigest()
    family=family or 'Harf '+str(int(signature[:12],16)%1000000).zfill(6)
    ps='Harf'+hashlib.sha256((family+signature).encode()).hexdigest()[:12]+'-Regular'
    font['name'].names=[r for r in font['name'].names if r.platformID!=1]
    for r in font['name'].names:
        if r.nameID in (1,3,4,6,16):
            name=family if r.nameID in (1,16) else family+' Regular'
            if r.nameID in (3,6): name=ps
            r.string=name.encode(r.getEncoding())
    buf=io.BytesIO()
    font.save(buf)
    results=[e.png_canvas(a,c) for a,c in zip(results,e.EXPORT)]
    encoded={c:e.image_to_png_bytes(a) for c,a in zip(e.EXPORT,results)}
    return dict(name=family,font=encode(buf.getvalue()),zip=encode(e.create_zip_from_results(results,encoded).getvalue()),
        png={c:encode(b.getvalue()) for c,b in encoded.items()})


headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'}
async def home(request):
    return HTMLResponse(Path(__file__).with_name('index.html').read_text(encoding='utf8'),headers=headers)

# Single Uvicorn worker. Use the fair asyncio lock before reading large uploads.
gate=asyncio.Lock()
admitted=0
CAPACITY=4
WAIT_SECONDS=90
async def create(request):
    def error(status): return JSONResponse({},status_code=status,headers=headers)
    global admitted
    def full():
        return JSONResponse({"reason":"queue_full"},status_code=429,headers={**headers,"Retry-After":"15"})
    if admitted >= CAPACITY:
        return full()
    admitted += 1
    acquired=False
    deferred=False
    try:
        try:
            await asyncio.wait_for(gate.acquire(),timeout=WAIT_SECONDS)
        except asyncio.TimeoutError:
            return JSONResponse({"reason":"queue_timeout"},status_code=429,headers={**headers,"Retry-After":"15"})
        acquired=True
        try:
            async def read():
                body=bytearray()
                async for chunk in request.stream():
                    if len(body)+len(chunk)>16000000: return None
                    body.extend(chunk)
                return body
            raw=await asyncio.wait_for(read(),35)
            if raw is None: return error(413)
            data=json.loads(raw)
            if not isinstance(data,dict): return error(400)
            job=asyncio.create_task(asyncio.to_thread(render,data.get('letters'),data.get('options',{}),data.get('fixes',{})))
            try:
                result=await asyncio.shield(job)
            except asyncio.CancelledError:
                # The thread keeps running after cancellation. Keep its lock until it exits.
                deferred=True
                job.add_done_callback(release_cancelled_job)
                raise
            return JSONResponse(result,headers=headers)
        except (ValueError,TypeError,asyncio.TimeoutError,TimeoutError,OverflowError,RecursionError,OSError,e.cv2.error,Image.DecompressionBombError):
            return error(400)

    finally:
        if not deferred:
            admitted -= 1
        if acquired and not deferred:
            gate.release()

def release_cancelled_job(job):
    global admitted
    admitted -= 1
    gate.release()
    if not job.cancelled():
        job.exception()

async def ready(request):
    return JSONResponse({"ready":True,"version":"TR11","build":"queue-1"},headers=headers)

from starlette.middleware.cors import CORSMiddleware
PWA_FILES = {
    'manifest.webmanifest': 'application/manifest+json',
    'sw.js': 'application/javascript',
    'apple-touch-icon.png': 'image/png',
    'icon-192.png': 'image/png',
    'icon-512.png': 'image/png',
}

async def pwa_file(request):
    filename = request.url.path[1:]
    return FileResponse(Path(__file__).with_name(filename),
                        media_type=PWA_FILES[filename], headers=headers)

pwa_routes = [Route('/' + name, pwa_file) for name in PWA_FILES]
app=Starlette(routes=[*pwa_routes, Route('/ready',ready),Route('/',home),Route('/generate',create,methods=['POST'])])

app=CORSMiddleware(app,allow_origins=[os.getenv('WEB_ORIGIN','https://harf-gp2.vercel.app')],allow_methods=['GET','POST'],allow_headers=['X-Key','Content-Type'])
