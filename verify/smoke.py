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
rng=random.Random(923)
def order():return rng.sample([0,1,2,3],4)
def run():
    noise=Image.frombytes('RGB',(256,256),random.Random(9).randbytes(256*256*3))
    part=noise.copy();part.paste((0,0,0),(0,64,256,256))
    red=pic(Image.new('RGB',(256,256),'red'))
    steps=Image.new('RGB',(256,256))
    for i in range(8):
        steps.paste((100+4*i,)*3,(32*i,0,32*i+32,256))
    for b in order():
        msg=[red,pic(steps),text("Describe the two images.")]
        n=request(b,msg,count=True)
        first=request(b,msg,True,6)
        again=request(b,msg,True,6)
        print('CACHE',b,n,first,again,first[0]==again[0],flush=True)
        assert n==first[1]==again[1] and again[2]==n-1
procs=[]
try:
    for b in range(4):
        log=open('server%d.log'%b,'w')
        p=subprocess.Popen(['taskset','-c','0-3','build/bin/llama-server','-m',sys.argv[1],'--mmproj','mm.gguf','-t','4','-tb','4','-np','1','-c','2048','--image-max-tokens','256','--port',str(8500+b),'--no-warmup','--no-webui']+[[],['--pixel-prune'],['--pixel-prune-threshold','4'],['--pixel-prune','--pixel-prune-threshold','8']][b],stdout=log,stderr=log)
        procs.append(p)
        for k in range(180):
            assert p.poll() is None
            try:url(f'http://127.0.0.1:{8500+b}/health');break
            except Exception:time.sleep(1)
    print(open("/proc/loadavg").read())
    run()
    print(open("/proc/loadavg").read())
finally:
    for p in procs:
        p.terminate()
        try:p.wait(timeout=10)
        except Exception:p.kill()
