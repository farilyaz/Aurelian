from PIL import Image
S=['20251028220042','20251028220955','20251028225813','20251029010146']; W=Image.new('L',(1840,1880))
for i,s in enumerate(S): p=Image.open(f'sheet_{s}.png'); p.thumbnail((910,930)); W.paste(p,(i%2*920,i//2*940))
W.save('four.png')
