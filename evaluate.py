import os,json,shutil,csv
os.environ.update(TF_NUM_INTRAOP_THREADS='5',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
import tensorflow as tf,numpy as np
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
from prepare import names
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=np.load('data.npz')
x,y,tr,va,te=[d[k] for k in ['x','y','tr','va','te']]
def predict(m,ids,flip):
    p=m.predict(x[ids],batch_size=128,verbose=0)
    if flip:p=(p+m.predict(x[ids,:,::-1],batch_size=128,verbose=0))/2
    return p
def metrics(ids,p):
    return classification_report(y[ids],p.argmax(1),target_names=names,output_dict=True,zero_division=0)
runs=[]
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
for n in sorted(Path('.').glob('exp*.keras')):
    m=tf.keras.models.load_model(n,compile=False)
    h=np.genfromtxt(n.with_suffix('.csv'),delimiter=',',names=True,ndmin=1)
    for a,key,title in zip(ax,['accuracy','loss'],['Độ chính xác','Hàm mất mát']):
        line=a.plot(h['epoch']+1,h['val_'+key],label=n.stem)[0]
        a.plot(h['epoch']+1,h[key],ls='--',alpha=.6,color=line.get_color())
        a.set(title=title,xlabel='Vòng huấn luyện');a.legend();a.grid(alpha=.2)
    for flip in [False,True]:
        p=predict(m,va,flip)
        r=metrics(va,p)
        runs.append(dict(model=n.name,epoch=int(h['val_accuracy'].argmax()+1),flip=flip,accuracy=r['accuracy'],macro=r['macro avg']['f1-score'],params=m.count_params()))
fig.suptitle('Nét liền là validation, nét đứt là train');fig.tight_layout();fig.savefig('history.png',dpi=160)
best=max(runs,key=lambda t:t['accuracy'])
print(runs,flush=True)
shutil.copy(best['model'],'best.keras')
m=tf.keras.models.load_model('best.keras',compile=False)
p=predict(m,te,best['flip']);pred=p.argmax(1)
cm=confusion_matrix(y[te],pred)
r=metrics(te,p)
summary=dict(classes=names,report=r,cm=cm.tolist(),correct=int(cm.trace()),total=len(te),experiments=runs,best=best)
Path('metrics.json').write_text(json.dumps(summary,indent=2))
print(summary)
with open('predictions.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['path','true','pred','confidence']+names)
    for path,a,b,row in zip(d['paths'][te],y[te],pred,p):w.writerow([path,names[a],names[b],row.max(),*row])
fig,a=plt.subplots(figsize=(8,5.6))
ConfusionMatrixDisplay(cm,display_labels=names).plot(ax=a,cmap='Blues',colorbar=False,values_format='d')
a.set(xlabel='Nhãn dự đoán',ylabel='Nhãn dữ liệu');fig.tight_layout();fig.savefig('cm.png',dpi=160)
fig,a=plt.subplots(figsize=(9,3.7))
a.bar(names,np.bincount(y[tr]),color='#00766a');a.bar_label(a.containers[0]);a.set_ylim(0,7400);a.set_ylabel('Số ảnh huấn luyện');fig.tight_layout();fig.savefig('counts.png',dpi=160)
