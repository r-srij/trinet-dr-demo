# TriNet-DR demo website

A small web page where you drop in a retinal (fundus) photo and a neural network
(EfficientNet-B4, then CBAM attention, then a Vision Transformer) estimates one of five
diabetic-retinopathy grades.

**This is a student research demo and not a medical device.** It has not been clinically validated.
Do not use it to diagnose anyone, and do not upload photos of real patients.

## How it is put together

| Part | What it is |
| --- | --- |
| `public/index.html` | The web page. Vercel serves it straight from its CDN. |
| `app.py` | A small Flask program (one Vercel Function): `POST /api/predict` takes a photo and answers with the grade; `GET /api/health` says whether the model is connected. |
| `requirements.txt` | What Vercel installs for `app.py`: Flask, NumPy, ONNX Runtime and OpenCV. PyTorch is not needed. |
| the model | `trinet_dr.onnx` (about 250 MB). It is **not** in this repository. It is attached to a GitHub Release, and the environment variable `MODEL_URL` holds its download link. |

The first photo after a quiet period is slow: the function has to download and open the model.
The next ones take a few seconds.

## Setting it up

Follow `START-HERE.html` from the zip file this folder came in.
Short version: convert your trained model to `trinet_dr.onnx` with `export_onnx.py` in Colab, attach it to a
GitHub Release of this repository, then import the repository into Vercel and add an environment variable
called `MODEL_URL` whose value is the direct download link of that file.

## Photos and privacy

The page shrinks your photo in the browser, sends it to the function, and gets the answer back.
The code does not save photos anywhere. (Vercel itself keeps normal request logs.)
