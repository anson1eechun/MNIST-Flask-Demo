import os
import io
import base64
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

MODEL_PATH = 'mnist_cnn.h5'

app = Flask(__name__)

# fail fast: 沒模型直接擋
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f'找不到 {MODEL_PATH},請先執行: python train_model.py'
    )

print(f'載入模型: {MODEL_PATH}')
model = load_model(MODEL_PATH)
print('模型載入完成')


def preprocess(image_bytes):
    # ① PNG → 灰階
    img = Image.open(io.BytesIO(image_bytes)).convert('L')

    # ② 反相: 畫布白底黑筆, MNIST 是黑底白字
    img = ImageOps.invert(img)

    # ③ getbbox 找畫的範圍,裁掉邊界全黑區
    bbox = img.getbbox()
    if bbox is None:
        return None  # 空圖回 None
    img = img.crop(bbox)

    # ④ 等比縮放到最長邊 20 px (MNIST 數字實際大約 20x20)
    w, h = img.size
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # ⑤ 貼到 28x28 全黑畫布的中央
    canvas = Image.new('L', (28, 28), color=0)
    canvas.paste(img, ((28 - new_w) // 2, (28 - new_h) // 2))

    arr = np.array(canvas, dtype='float32') / 255.0
    return arr.reshape(1, 28, 28, 1)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not data or 'image' not in data:
        return jsonify({'error': 'missing image'}), 400

    # dataURL = "data:image/png;base64,XXXX" 拆 ',' 取後半
    b64 = data['image'].split(',', 1)[-1]
    try:
        image_bytes = base64.b64decode(b64)
    except Exception:
        return jsonify({'error': 'invalid base64'}), 400

    arr = preprocess(image_bytes)
    if arr is None:
        return jsonify({'error': '畫布是空的,請先畫一個數字'}), 400

    probs = model.predict(arr, verbose=0)[0]
    digit = int(probs.argmax())
    confidence = float(probs[digit])
    top3 = sorted(enumerate(probs), key=lambda x: -x[1])[:3]

    return jsonify({
        'digit': digit,
        'confidence': confidence,
        'top3': [
            {'digit': int(d), 'prob': float(p)}
            for d, p in top3
        ],
    })


if __name__ == '__main__':
    # macOS 常見 5000 被 AirPlay 佔用, 預設改 5001; 可用 PORT=5000 python app.py 覆寫
    port = int(os.environ.get('PORT', 5001))
    print(f'開啟 http://localhost:{port}')
    # debug=True 給開發用, ngrok 公開時記得關掉
    app.run(debug=True, host='0.0.0.0', port=port)
