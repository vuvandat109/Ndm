import numpy as np, csv,zipfile,io,sys,hashlib,json
from PIL import Image
from sklearn.model_selection import train_test_split
from pathlib import Path
names='angry disgust fear happy neutral sad surprise'.split()
if __name__=='__main__':
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'fer2013.zip')
    if not path.exists():
        import requests
        r=requests.get('https://api.kaggle.com/v1/datasets/download/msambare/fer2013',timeout=180)
        r.raise_for_status()
        if not zipfile.is_zipfile(io.BytesIO(r.content)): raise ValueError('Download FER2013 manually from Kaggle')
        path.write_bytes(r.content)
    z=zipfile.ZipFile(path)
    seen=set(); xs=[];ys=[];paths=[]; excluded=[];counts={}
    for f in sorted(z.namelist()):
        if not f.lower().endswith(('.jpg','.png','.jpeg')):continue
        part,label,_=f.split('/')[-3:]
        counts[part+'/'+label]=counts.get(part+'/'+label,0)+1
        a=np.asarray(Image.open(io.BytesIO(z.read(f))).convert('L'))
        assert a.shape==(48,48)
        h=hashlib.sha256(a.tobytes()).digest()
        if part=='train' and h in seen:excluded.append(f);continue
        seen.add(h)
        xs.append(a);ys.append(names.index(label));paths.append(f)
        if part=='test': ntest=len(xs)
    y=np.array(ys)
    tr,va=train_test_split(np.arange(ntest,len(y)),stratify=y[ntest:],test_size=.1,random_state=42)
    te=np.arange(ntest)
    np.savez('data.npz',x=np.array(xs)[...,None],y=y,tr=tr,va=va,te=te,paths=paths)
    stats=dict(raw=counts,removed=len(excluded),classes=names,**{k:np.bincount(y[i]).tolist() for k,i in [('train',tr),('val',va),('test',te)]})
    print(stats)
    Path('stats.json').write_text(json.dumps(stats,indent=2))
    Path('excluded.txt').write_text('\n'.join(excluded))
    with open('split.csv','w',newline='') as file:
        w=csv.writer(file);w.writerow(['path','set'])
        for name,idx in [('train',tr),('val',va),('test',te)]:w.writerows((paths[i],name) for i in idx)
