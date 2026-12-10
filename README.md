# Tóm tắt tin tức tiếng Việt

## Cài đặt
```
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Chạy website
```
python app.py
```
Mở trình duyệt: http://127.0.0.1:5000

## Chạy đánh giá ROUGE (cần file merged_data.csv cùng thư mục)
```
python evaluate.py
python evaluate.py --num-sentences 3 --limit 50
```
