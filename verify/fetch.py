from PIL import Image
import urllib.request,json,struct,glob
for d in ['ScreenSpot-v2','ScreenSpot-Pro']:
 j=json.load(urllib.request.urlopen('https://datasets-server.huggingface.co/first-rows?dataset=lmms-lab/'+d+'&config=default&split=train',timeout=60))
 for i,x in enumerate(j['rows'][:5]):
    urllib.request.urlretrieve(x['row']['image']['src'],d+str(i)+'.png')
for i,p in enumerate(sorted(glob.glob('Screen*.png'))):
 im=Image.open(p).convert('RGB')
 w,h=im.size
 scale=min(1,(1395*1024/(w*h))**0.5)
 x,y=round(w*scale/32),round(h*scale/32)
 if x*y>1395:x=1395//y
 with open('gui%d.rgb'%i,'wb') as f:
    f.write(struct.pack('<ii',x*32,y*32));f.write(im.resize((x*32,y*32),Image.Resampling.BICUBIC).tobytes())
