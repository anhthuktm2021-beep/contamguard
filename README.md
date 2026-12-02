# contamguard   
## Quyết định thiết kế
- Tự thêm token `<|endoftext|>` vào đầu câu (add_bos=True) vì Qwen không tự thêm BOS,
  để token thật đầu tiên cũng có log-prob. Đặt add_bos=False để bỏ.

## Cách chạy thử
    source .venv/bin/activate
    python scripts/try_backend.py
    pytest -m "not slow"   # test nhanh
    pytest                 # tất cả, gồm test cần model

## Scoring hiện có
- mean log-prob, Min-K% Prob, Min-K%++ (cần mu, sigma từ backend)
- PFR: chưa cài, đã có chỗ trong scoring/pfr.py