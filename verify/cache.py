import base64,io,json,os,random,re,statistics,subprocess,sys,time,urllib.request
from PIL import Image
def url(d):
    with urllib.request.urlopen(d,timeout=180) as f:return f.read()
def request(b,msg,cache=False,limit=1,count=False):
    body=dict(messages=[dict(role="user",content=msg)],logprobs=True,top_logprobs=3,temperature=0,seed=123,cache_prompt=cache,max_tokens=limit,model="test")
    u=f'http://127.0.0.1:{8500+b}/v1/chat/completions'+('/input_tokens' if count else '')
    start=time.perf_counter()
    r=json.loads(url(urllib.request.Request(u,json.dumps(body).encode(),{'Content-Type':'application/json'})))
    if count:return r['input_tokens']
    elapsed=(time.perf_counter()-start)*1000
    print('top',[[[v['token'],round(v['logprob'],5)] for v in t['top_logprobs']] for t in r['choices'][0]['logprobs']['content']],flush=True)
    return (r['choices'][0]['message']['content'],r['usage']['prompt_tokens'],r['timings']['cache_n'],r['timings']['prompt_ms'],elapsed)
def pic(im):
    f=io.BytesIO();im.save(f,'PNG')
    return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()))
def text(s):return dict(type='text',text=s)
def stats(x):return [round(t,3) for t in (statistics.median(x),sorted(x)[int(.95*len(x)+.999)-1],min(x),max(x))]
def run():
    noise=Image.frombytes('RGB',(256,256),random.Random(9).randbytes(256*256*3))
    part=noise.copy();part.paste((0,0,0),(0,64,256,256))
    red=pic(Image.new('RGB',(256,256),'red'))
    for b in (1,):
        msg=[red,pic(part),text("Describe the two images.")]
        n=request(b,msg,count=True)
        first=request(b,msg,True,6)
        again=request(b,msg,True,6)
        print('CACHE',b,n,first,again,flush=True)
        cold=request(b,msg,False,6)
        hot=request(b,msg,True,6)
        print('recheck',cold,hot,flush=True)
        assert n==first[1] and again[2]>0
procs=[]
try:
    for b in (1,):
        log=open('server%d.log'%b,'w')
        p=subprocess.Popen(['taskset','-c','0-3','build/bin/llama-server','-m',sys.argv[1],'--mmproj','mm.gguf','-t','4','-tb','4','-np','1','-c','2048','--image-max-tokens','256','--port',str(8500+b),'--no-warmup','--no-webui','-ub',sys.argv[2],'-lv','4']+(['--pixel-prune'] if b else []),stdout=log,stderr=log)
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
