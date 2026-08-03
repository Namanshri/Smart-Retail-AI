# Smart Retail & Customer Intelligence Platform

## Run locally

**Required interpreter: Python 3.11 (64-bit).** TensorFlow 2.18 and this
project's NumPy pin do not support Python 3.13. Check with `py -3.11 --version`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --timeout 120 --retries 10 -r requirements.txt
python train_product_model.py
$env:DEMO_API_KEY="retail-demo-key"
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs`. Click **Authorize** and enter `retail-demo-key` as `X-API-Key`.

## Fast demo order

1. Call `/analyze-sentiment` with `The staff was excellent and I love this store.`
2. Call `/chatbot` with `What is your return policy?`
3. Enroll one consenting person with `/enroll-face`, then use the same image with `/recognize-face`.
4. Use a Fashion-MNIST-like image with `/classify-product` after training.
5. Open `/dashboard/stats` and take a screenshot.

## Ethical limits

Face features are used only for explicit, revocable demo enrollment. Do not use this application for covert monitoring, public-space identification, employment decisions, or customer eligibility/pricing decisions.

## Docker

```powershell
docker build -t smart-retail-ai .
docker run -p 8000:8000 -e DEMO_API_KEY=retail-demo-key smart-retail-ai
```
