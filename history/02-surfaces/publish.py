from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import shutil,base64,hashlib,struct,json
out=Path('../../outputs/Phone-Roof-V2')
glb=out/'Roof-V2.glb';m=glb.read_bytes()
d=json.loads(m[20:20+struct.unpack_from('<I',m,12)[0]])
v=Path('viewer.html').read_text(encoding='utf-8-sig')
images={'COVER':'view','D0':'old-detail','D1':'detail','S0':'old-side','S1':'side'}
for key,fn in images.items():
 v=v.replace('__'+key+'__',base64.b64encode(Path(fn+'-view.jpg').read_bytes()).decode())
v=v.replace('__GLB__',base64.b64encode(m).decode())
(out/'Viewer-V2.html').write_text(v,encoding='utf-8')
assert base64.b64decode(v.split('const payload="')[1].split('"')[0])==m
for src,dst in [('inside','Interior'),('view','Roof'),('corner','Louvers'),('base','Plinths'),('ac','Equipment'),('west','Stairs')]:
 shutil.copyfile(src+'-view.jpg',out/(dst+'.jpg'))
board=Image.new('RGB',(2560,1692),'#ffffff');draw=ImageDraw.Draw(board)
def text(pos,s,sz,bold=0,ink='#183947'):
 f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz)
 draw.text(pos,s,font=f,fill=ink,anchor='lm')
text((30,47),'屋顶设备区   /   同机位模型对比',45,1)
text((1880,50),'手机单目视频     ·     两版均由 GLB 回读渲染',30,0,'#47616d')
for idx,(x,title) in enumerate([(28,'V1    视频重建'),(1292,'V2    连续贴图与结构拟合')]):
 draw.rectangle([x,96,x+1239,157],fill='#445c69' if not idx else '#086961')
 text((x+20,124),title,31,1,'#ffffff')
 for j,src in enumerate(['detail','side']):
    board.paste(Image.open(('old-' if idx==0 else '')+src+'-view.jpg'),(x,167+j*728))
text((30,1640),'上排检查地砖、积水与基座，已隐藏近侧百叶。下排保留完整围护，可检查立柱和叶片。V2 的重复构件与遮挡区域按画面拟合。',29,0,'#405c69')
board.save(out/'Compare.jpg',quality=96,subsampling=0)
board.resize((1280,846),Image.Resampling.LANCZOS).save('comp-small.jpg',quality=94)
print('sha256',hashlib.sha256(m).hexdigest(),'images',len(d['images']))
print([(node['name'],sum(d['accessors'][p['indices']]['count']//3 for p in d['meshes'][node['mesh']]['primitives']))for node in d['nodes']])
