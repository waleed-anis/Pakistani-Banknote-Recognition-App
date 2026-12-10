# 💵 Pakistani Banknote Recognition

A deep learning (CNN) model that recognises **Pakistani banknotes** from an image and tells the denomination, or flags the image as **"Not a Currency"**. Built with TensorFlow / Keras.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Accuracy](https://img.shields.io/badge/Validation%20accuracy-99.75%25-brightgreen)

## 🎯 Results

| Metric | Value |
|--------|-------|
| Validation accuracy (original, non-augmented images) | **99.75%** |
| Validation images | 802 |
| Classes | 8 |
| Model size | ~5.6 MB (458,184 parameters) |

Per-class precision and recall are 0.99 to 1.00 for all 8 classes (full classification report and confusion matrix are in the notebook).

## 🏷️ Classes

`10 Rupees` · `20 Rupees` · `50 Rupees` · `100 Rupees` · `500 Rupees` · `1000 Rupees` · `5000 Rupees` · `Not a Currency`

## 🧠 Approach

1. **Data:** 4,014 images in 8 classes, split 80/20 into train and validation (3,212 / 802).
2. **Class balancing and augmentation:** after the split, training data is balanced to 700 images per class and validation to 300 per class using random rotation, zoom and brightness changes. Final accuracy is measured on the **original, un-augmented** validation images only.
3. **Model:** a custom CNN with 4 convolution blocks (32, 64, 128, 256 filters) with BatchNormalization and MaxPooling, then GlobalAveragePooling, Dense(256), Dropout(0.3) and a softmax output. Input size is 256x256 RGB.
4. **Training:** Adam (lr 3e-4), EarlyStopping, ReduceLROnPlateau and ModelCheckpoint. Training stopped early and the best weights (epoch 65) were restored.

## 📁 Repository contents

| File | Description |
|------|-------------|
| `currency_cnn_train.ipynb` | Full training and evaluation notebook |
| `Best_model.keras` | Trained model (best validation loss) |
| `valid/` | Sample validation images |

## 📦 Dataset

The full dataset (about 2 GB) is **not included** because of its size. To retrain, place your images in one folder per class (the folder name is the class name) and set the `dataset` path in the notebook.

## 🚀 Usage

```bash
pip install tensorflow numpy pillow
```

```python
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("Best_model.keras")
class_names = ['10 Rupees', '100 Rupees', '1000 Rupees', '20 Rupees',
               '50 Rupees', '500 Rupees', '5000 Rupees', 'Not a Currency']

img = tf.keras.utils.load_img("note.jpg", target_size=(256, 256))
x = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)  # rescaling is inside the model

probs = model.predict(x)[0]
print(class_names[int(np.argmax(probs))], f"({probs.max():.1%})")
```

## 🔮 Future work

- Web or mobile app (Streamlit / Flask / TFLite) for real-time camera recognition
- Test on more lighting conditions, backgrounds and worn or folded notes
- Fake-note detection

## 👤 Author

**Waleed Anis**: Karachi, Pakistan · [GitHub](https://github.com/waleed-anis)
