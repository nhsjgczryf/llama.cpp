import base64,io,json,os,random,re,statistics,subprocess,sys,time,urllib.request
from PIL import Image
def url(d):
    with urllib.request.urlopen(d,timeout=180) as f:return f.read()
def request(b,msg,cache=False,limit=1,count=False):
    body=dict(messages=[dict(role="user",content=msg)],temperature=0,seed=123,cache_prompt=cache,max_tokens=limit,model="test")
    u=f'http://127.0.0.1:{8500+b}/v1/chat/completions'+('/input_tokens' if count else '')
    start=time.perf_counter()
    r=json.loads(url(urllib.request.Request(u,json.dumps(body).encode(),{'Content-Type':'application/json'})))
    if count:return r['input_tokens']
    elapsed=(time.perf_counter()-start)*1000
    return (r['choices'][0]['message']['content'],r['usage']['prompt_tokens'],r.get('timings',{}).get('cache_n',-1),r.get('timings',{}).get('prompt_ms',-1),elapsed)
def pic(im):
    f=io.BytesIO();im.save(f,'PNG')
    return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()))
def text(s):return dict(type='text',text=s)
def stats(x):return [round(t,3) for t in (statistics.median(x),sorted(x)[int(.95*len(x)+.999)-1],min(x),max(x))]
def run():
    noise=Image.frombytes('RGB',(256,256),random.Random(9).randbytes(256*256*3))
    part=noise.copy();part.paste((0,0,0),(0,64,256,256))
    red=pic(Image.new('RGB',(256,256),'red'))
    for b in (0,1):
        msg=[red,pic(part),text("Describe the two images.")]
        n=request(b,msg,count=True)
        first=request(b,msg,True,6)
        again=request(b,msg,True,6)
        print('CACHE',b,n,first,again,flush=True)
        if n!=first[1] or again[2]==0 or first[0]!=again[0]:
            print('CACHE MISMATCH',b,flush=True)
        warm=request(b,msg,True,6)
        print('CACHE3',b,warm,flush=True)
    if sys.argv[1]=='q.gguf':
        for name,im in [('random',noise),('partial',part)]:
            msg=[pic(im),text('Describe this image.')]
            times=[[],[]]
            for i in range(-3,12):
                for b in (i%2,1-i%2):
                    r=request(b,msg)
                    if i>=0:
                        print('RUN',name,b,i,r,flush=True)
                        times[b].append(r)
            for b in (0,1):
                print('LATENCY',name,b,'prefill',stats([r[3] for r in times[b]]),'e2e',stats([r[4] for r in times[b]]),flush=True)
    for d in ('ScreenSpot-v2','ScreenSpot-Pro'):
        dataset=json.loads(url('https://datasets-server.huggingface.co/first-rows?dataset=lmms-lab/'+d+'&config=default&split=train'))
        score=[0,0]
        for j,item in enumerate(dataset['rows'][:3]):
            row=item['row'];im=Image.open(io.BytesIO(url(row['image']['src']))).convert('RGB')
            instruction=row['instruction']
            x,y,w,h=row['bbox']
            if d.endswith('Pro'):w-=x;h-=y
            msg=[pic(im),text('Locate the UI element for this task: '+instruction+'. Return only its center as [x, y] with both coordinates normalized to 0-1000.')]
            for b in (j%2,1-j%2):
                r=request(b,msg,False,24)
                m=re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]',r[0])
                hit=bool(m and x<=int(m[1])*im.width/1000<=x+w and y<=int(m[2])*im.height/1000<=y+h)
                score[b]+=hit
                print('GROUND',sys.argv[1],d,j,row['img_filename'],b,r,hit,flush=True)
        print('ACCURACY',sys.argv[1],d,score,'/3',flush=True)
procs=[]
try:
    for b in (0,1):
        log=open('server%d.log'%b,'w')
        p=subprocess.Popen(['taskset','-c','0-3','build/bin/llama-server','-m',sys.argv[1],'--mmproj','mm.gguf','-t','4','-tb','4','-np','1','-c','2048','--image-max-tokens','256','--port',str(8500+b),'--no-warmup','--no-webui']+(['--pixel-prune'] if b else []),stdout=log,stderr=log)
        procs.append(p)
        for k in range(180):
            assert p.poll() is None
            try:url(f'http://127.0.0.1:{8500+b}/health');break
            except Exception:time.sleep(1)
    run()
finally:
    for p in procs:
        p.terminate()
        try:p.wait(timeout=10)
        except Exception:p.kill()
