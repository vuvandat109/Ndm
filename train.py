import os,sys
os.environ.update(TF_NUM_INTRAOP_THREADS='7',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
import numpy as np, tensorflow as tf
from tensorflow import keras as k
from tensorflow.keras import layers as L
k.utils.set_random_seed(42)
d=np.load('data.npz')
x,y,tr,va=[d[i] for i in ['x','y','tr','va']]
exp=int(sys.argv[1]) if len(sys.argv)>1 else 2
epochs=int(sys.argv[2]) if len(sys.argv)>2 else 25
prefix=f'exp{exp}'
m=k.Sequential([k.Input((48,48,1)),L.Rescaling(1/255.)])
for i,c in enumerate([16,32,64,96] if exp in (2,3,4,5,7) else [16,32,64]):
    m.add(L.Conv2D(c,3,strides=2 if i==0 else 1,padding='same',activation='relu'))
    if i:m.add(L.MaxPool2D())
m.add(L.Flatten())
m.add(L.Dense(128,activation='relu'))
m.add(L.Dropout(.5 if exp==5 else .3))
m.add(L.Dense(7,activation='softmax'))
if exp==1: epochs=min(epochs,12)
if exp==3:
    epochs=min(epochs,8)
    m=k.models.load_model("exp2.keras",compile=False)
m.compile(k.optimizers.Adam(.0002 if exp==3 else .0005 if exp==4 else .001),'sparse_categorical_crossentropy',metrics=['accuracy'])
def augment(a,b):
    a=tf.image.random_flip_left_right(a)
    return tf.image.random_crop(tf.pad(a,[[0,0],[2,2],[2,2],[0,0]],mode='REFLECT'),tf.shape(a)),b
ds=tf.data.Dataset.from_tensor_slices((x[tr],y[tr])).shuffle(len(tr),seed=42).batch(128)
if exp in (2,3,4,5,6,7):ds=ds.map(augment)
weights=(len(tr)/(7*np.bincount(y[tr])))**.5
m.summary()
m.fit(ds.prefetch(2),validation_data=(x[va],y[va]),epochs=epochs,verbose=2,
 class_weight=dict(enumerate(weights)) if exp in (3,7) else None,
 callbacks=[k.callbacks.CSVLogger(prefix+'.csv'),k.callbacks.ModelCheckpoint(prefix+'.keras',monitor='val_accuracy',save_best_only=True),k.callbacks.ReduceLROnPlateau(monitor='val_loss',patience=3,factor=.5),k.callbacks.EarlyStopping(monitor='val_accuracy',patience=8)])
