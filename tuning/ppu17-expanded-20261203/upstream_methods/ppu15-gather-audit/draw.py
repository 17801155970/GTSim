from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json
D=Path(__file__).parent
font=lambda n,b=False:ImageFont.truetype("C:/Windows/Fonts/msyh"+("bd" if b else "")+".ttc",n)
im=Image.new("RGB",(1800,1000),"white");d=ImageDraw.Draw(im)
d.text((70,45),"稀疏注意力 gather 回填：按地址排序仍回到原 score 列",font=font(48,True),fill="#142f3c")
d.text((72,120),"地址合并只改变访存发出顺序，slot 映射恢复 top-k 的原始位置",font=font(28),fill="#506873")
d.line((70,180,1730,180),fill="#9eb8c0",width=3)
x0,y0=100,270
d.rounded_rectangle((x0,y0,x0+520,y0+450),20,fill="#eaf3fb",outline="#173c4a",width=3)
d.text((x0+25,y0+25),"原始 top-k / score 列",font=font(30,True),fill="#173c4a")
ids=[523,534,523,556, -1,545]
for i,v in enumerate(ids):
 d.rounded_rectangle((x0+35,y0+90+i*55,x0+460,y0+132+i*55),10,fill="#d4efe5" if v>=0 else "#fff0cc",outline="#173c4a",width=2)
 d.text((x0+55,y0+98+i*55),f"slot {i:02d}   index = {v}",font=font(24),fill="#173c4a")
d.rounded_rectangle((x0+35,y0+90+6*55,x0+460,y0+132+6*55),10,fill="#d4efe5",outline="#173c4a",width=2)
d.text((x0+55,y0+98+6*55),"slot 06   index = 545",font=font(24),fill="#173c4a")
d.rounded_rectangle((700,y0,1160,y0+450),20,fill="#fff0cc",outline="#173c4a",width=3)
d.text((730,y0+25),"排序后的地址请求",font=font(30,True),fill="#173c4a")
for i,v in enumerate([523,523,534,545,556]):
 d.rounded_rectangle((735,y0+90+i*60,1125,y0+136+i*60),10,fill="#f8dfaa",outline="#173c4a",width=2)
 d.text((755,y0+99+i*60),f"request {i}   KV[{v}]",font=font(24),fill="#173c4a")
d.rounded_rectangle((1300,y0,1700,y0+450),20,fill="#d4efe5",outline="#173c4a",width=3)
d.text((1330,y0+25),"回填 score 列",font=font(30,True),fill="#173c4a")
for i,v in enumerate([523,534,523,556,-1,545]):
 d.rounded_rectangle((1335,y0+90+i*55,1660,y0+132+i*55),10,fill="#d4efe5" if v>=0 else "#fff0cc",outline="#173c4a",width=2)
 d.text((1355,y0+98+i*55),f"slot {i:02d} ← {v}",font=font(22),fill="#173c4a")
for a,b in [(620,700),(1180,1300)]:
 d.line((a,495,b,495),fill="#173c4a",width=5)
 d.polygon([(b,495),(b-18,483),(b-18,507)],fill="#173c4a")
d.rounded_rectangle((100,790,1700,910),20,fill="#f5f7f8",outline="#a4b7be",width=2)
d.text((130,820),"若省略 slot 映射，重复 index 和无效 -1 会把结果写入错误列。复核中故意省略映射时，三种输入共出现 680 个错误 slot。",font=font(27),fill="#173c4a")
im.save(D/"gather-slot回填.png")


