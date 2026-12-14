import os, io, secrets, json, base64, asyncio
from pathlib import Path
from PIL import Image
from fontTools.ttLib import TTFont
from starlette.applications import Starlette
from starlette.responses import JSONResponse, HTMLResponse
from starlette.routing import Route
import engine as e

e.torch.set_num_threads(1)
e.cv2.setNumThreads(1)
Image.MAX_IMAGE_PIXELS=5000000
code=os.environ['INVITE_CODE']
if not (16<=len(code)<=96 and code.isascii() and code.isalnum()):
    raise ValueError('Set INVITE_CODE to 16-96 random ASCII letters and digits')
if 'MODEL_PATH' not in os.environ:
    from huggingface_hub import hf_hub_download
    os.environ['MODEL_PATH']=hf_hub_download(repo_id='Elifyyn/harf-model',filename='font_generator.pth',token=os.environ['HF_TOKEN'])
model=e.load_model()
def encode(data):
    return base64.b64encode(data).decode('ascii')

def render(payload,options,fixes):
    if not all(isinstance(v,dict) for v in (payload,options,fixes)) or set(payload)!=set("ABCD") or not set(fixes)<=set(e.characters):
        raise ValueError()
    size=int(options.get("size",170))
    if not 100<=size<=206: raise ValueError()
    files={c:io.BytesIO(base64.b64decode(payload[c],validate=True)) for c in 'ABCD'}
    corrections={c:io.BytesIO(base64.b64decode(v,validate=True)) for c,v in fixes.items()}
    for f in [*files.values(),*corrections.values()]:
        im=Image.open(f)
        if max(im.size)>2000 or im.format not in ('JPEG','PNG'):
            raise ValueError('Görsel biçimi veya boyutu uygun değil.')
        f.seek(0)
    results=e.generate_alphabet(model,files,size,"Single" if options.get("single") else ("Fast" if options.get("mode")=="fast" else "Automatic"),
                                bool(options.get("weight",True)),bool(options.get("keep",True)))
    for c,f in corrections.items():
        sample=e.preprocess_uploaded_image(f,size=size)
        if e.np.ptp(sample)==0: raise ValueError()
        results[e.characters.index(c)]=e.np.where(sample<0,0,255).astype(e.np.uint8)
    font=TTFont(io.BytesIO(e.create_ttf_font_bytes(results)))
    family='GP2 '+secrets.token_hex(3).upper()
    for r in font['name'].names:
        if r.nameID in (1,3,4,6,16):
            name=family if r.nameID in (1,16) else family+' Regular'
            if r.nameID in (3,6): name=family.replace(' ','')+'-Regular'
            r.string=name.encode(r.getEncoding())
    buf=io.BytesIO()
    font.save(buf)
    return dict(name=family,font=encode(buf.getvalue()),zip=encode(e.create_zip_from_results(results).getvalue()),
        png={c:encode(e.image_to_png_bytes(a).getvalue()) for c,a in zip(e.characters,results)})


headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'}
async def home(request):
    return HTMLResponse(Path(__file__).with_name('index.html').read_text(encoding='utf8'),headers=headers)

gate=asyncio.Lock()
async def create(request):
    def error(status): return JSONResponse({},status_code=status,headers=headers)
    if not secrets.compare_digest(request.headers.get('x-key','').encode(),code.encode()):
        return error(403)
    if gate.locked(): return error(429)
    async with gate:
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
            result=await asyncio.to_thread(render,data.get('letters'),data.get('options',{}),data.get('fixes',{}))
            return JSONResponse(result,headers=headers)
        except (ValueError,TypeError,TimeoutError,OverflowError,RecursionError,OSError,e.cv2.error,Image.DecompressionBombError):
            return error(400)

async def ready(request):
    return JSONResponse({"ready":True},headers=headers)

from starlette.middleware.cors import CORSMiddleware
app=Starlette(routes=[Route('/ready',ready),Route('/',home),Route('/generate',create,methods=['POST'])])

app=CORSMiddleware(app,allow_origins=[os.getenv('WEB_ORIGIN','https://harf-gp2.vercel.app')],allow_methods=['GET','POST'],allow_headers=['X-Key','Content-Type'])
