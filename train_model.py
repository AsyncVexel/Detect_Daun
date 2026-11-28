"""Latih model PlantVillage via TFDS secara lokal.
Contoh: python train_model.py --epochs 10
Dataset diunduh otomatis oleh tensorflow-datasets; tidak perlu ZIP lokal.
"""
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

IMG_SIZE=(224,224); BATCH_SIZE=32; AUTOTUNE=tf.data.AUTOTUNE; SEED=42

def prep(image, label):
    return tf.cast(tf.image.resize(image, IMG_SIZE), tf.float32), label

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--output_dir",default=".")
    args=parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    (tr,va,te),info=tfds.load("plant_village",
        split=["train[:80%]","train[80%:90%]","train[90%:]"],
        as_supervised=True,with_info=True)
    names=info.features["label"].names; n=len(names)
    if n != 38: raise ValueError(f"Expected 38 classes, got {n}")
    tr=tr.map(prep,num_parallel_calls=AUTOTUNE).shuffle(3000,seed=SEED).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    va=va.map(prep,num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    te=te.map(prep,num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)

    aug=tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(.08),
        tf.keras.layers.RandomZoom(.1),
        tf.keras.layers.RandomContrast(.1)
    ])
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights="imagenet")
    base.trainable=False
    inp=tf.keras.Input((224,224,3))
    x=aug(inp); x=tf.keras.layers.Rescaling(1/127.5,offset=-1)(x)
    x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.3)(x)
    out=tf.keras.layers.Dense(n,activation="softmax")(x)
    model=tf.keras.Model(inp,out)
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])

    outdir=Path(args.output_dir); evaldir=outdir/"hasil_evaluasi"; evaldir.mkdir(parents=True,exist_ok=True)
    ckpt=outdir/"model_daun.keras"
    hist=model.fit(tr,validation_data=va,epochs=args.epochs,callbacks=[
        tf.keras.callbacks.ModelCheckpoint(ckpt,monitor="val_accuracy",mode="max",save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.3,patience=2,min_lr=1e-6)])
    model=tf.keras.models.load_model(ckpt)
    loss,acc=model.evaluate(te)
    print(f"Test accuracy: {acc:.4f}; test loss: {loss:.4f}")
    yt=np.concatenate([y.numpy() for _,y in te]); yp=np.argmax(model.predict(te),axis=1)
    report=classification_report(yt,yp,labels=np.arange(n),target_names=names,zero_division=0)
    print(report); (evaldir/"classification_report.txt").write_text(report,encoding="utf-8")
    disp=ConfusionMatrixDisplay(confusion_matrix(yt,yp,labels=np.arange(n)),display_labels=names)
    fig,ax=plt.subplots(figsize=(18,16)); disp.plot(ax=ax,xticks_rotation=90,cmap="Greens",colorbar=False)
    fig.tight_layout(); fig.savefig(evaldir/"confusion_matrix.png",dpi=160); plt.close(fig)
    for metric,title,filename in [("accuracy","Akurasi","grafik_akurasi.png"),("loss","Loss","grafik_loss.png")]:
        plt.figure(figsize=(7,4)); plt.plot(hist.history[metric],label="Training")
        plt.plot(hist.history["val_"+metric],label="Validation")
        plt.xlabel("Epoch"); plt.ylabel(title); plt.legend(); plt.tight_layout()
        plt.savefig(evaldir/filename,dpi=160); plt.close()
    model.save(ckpt)
    (outdir/"labels.json").write_text(json.dumps(names,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Selesai:",ckpt,"dan",outdir/"labels.json")

if __name__=="__main__": main()
