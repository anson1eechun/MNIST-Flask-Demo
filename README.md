# MNIST Flask Demo

Flask + CNN 手寫數字辨識。瀏覽器畫板寫一個 0–9,後端模型辨識並回傳 top3。

## 跑起來

```bash
# 1. 裝套件
pip install -r requirements.txt

# 2. 訓模型 (一次就好, CPU 約 5 分鐘)
python train_model.py

# 3. 啟動 Flask
python app.py

# 4. 開瀏覽器
# http://localhost:5000
```

## 檔案

- `train_model.py` — 訓 CNN 並存成 `mnist_cnn.h5`
- `app.py` — Flask + `/predict` + preprocess
- `templates/index.html` — 畫板 + 結果區
- `static/style.css` — 紫色漸層 + 三狀態結果區
- `static/script.js` — 畫板邏輯 + fetch /predict + top3

## /predict API

Request:
```json
POST /predict
{"image": "data:image/png;base64,iVBORw0KGgo..."}
```

Response (成功):
```json
{
  "digit": 7,
  "confidence": 0.9876,
  "top3": [
    {"digit": 7, "prob": 0.9876},
    {"digit": 1, "prob": 0.0089},
    {"digit": 9, "prob": 0.0021}
  ]
}
```

Response (錯誤): `400` + `{"error": "..."}`,三種訊息:
- `missing image` — body 沒附 image 欄位
- `invalid base64` — base64 字串損毀
- `畫布是空的,請先畫一個數字` — 空圖

## 用 curl 驗後端

```bash
b64=$(base64 -w 0 test_seven.png)
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d "{\"image\": \"data:image/png;base64,$b64\"}"
```

## 踩坑

- **Mac port 5000 被佔**: AirPlay Receiver,改 5001 或關 AirPlay
- **找不到 mnist_cnn.h5**: 先 `python train_model.py`
- **準確率掉到 60–70%**: preprocess 沒對齊 MNIST 分布。把 28×28 結果存出來看是不是黑底白字置中
- **手機畫線歪掉**: 一定要用 `getBoundingClientRect()` + viewport scaling,不能用 `offsetX`

## ngrok 給朋友連

```bash
ngrok http 5000
```

公開前把 `app.py` 的 `debug=True` 改 `False`。
