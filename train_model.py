import os
# 強制 CPU,每個人 GPU 環境不一樣會出事
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

MODEL_PATH = 'mnist_cnn.h5'

# 載資料
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 只取前 10000 筆加速,CPU 跑全部太久
X_train = X_train[:10000].reshape(-1, 28, 28, 1).astype('float32') / 255.0
y_train = y_train[:10000]
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# one-hot
y_train = to_categorical(y_train, 10)
y_test_oh = to_categorical(y_test, 10)

print(f"train: {X_train.shape}, test: {X_test.shape}")

# 蓋模型
model = Sequential([
    Conv2D(16, (3,3), activation='relu', padding='same', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax'),
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 中斷也不會白跑
ckpt = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy',
                      save_best_only=True, verbose=1)

model.fit(X_train, y_train,
          batch_size=32, epochs=5,
          validation_split=0.1,
          callbacks=[ckpt])

# 評估
loss, acc = model.evaluate(X_test, y_test_oh, verbose=0)
print(f"\n測試集準確率: {acc:.4f} (loss={loss:.4f})")
print(f"✅ 已儲存: {MODEL_PATH}")
