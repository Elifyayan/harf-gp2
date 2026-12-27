# Generative Font Designer

Harf Studio builds a usable TrueType font from four handwritten capitals (A, B, C and D). Writers can preview a message, replace individual characters and download a font for use in other applications.

Graduation Project II · SWE492 · Department of Software Engineering, Near East University

[Open Harf Studio online](https://harf-gp2.vercel.app/)

## Run the API locally

The repository contains the application code. You need an authorised copy of the trained font_generator.pth weights to run the model. Keep the file outside the repository. The following PowerShell commands use Python 3.10 on Windows. Run them in the repository root and replace the example path with your own.

    py -3.10 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    $env:MODEL_PATH = "C:\Models\font_generator.pth"
    .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8767

Visit http://127.0.0.1:8767/ready to check the local server. The web interface in this repository targets the hosted Render API by default. To use the local API for generation, set the JavaScript declaration to `const api=''` in your local copy of index.html and open http://127.0.0.1:8767/ in the same browser. Keep that change local. The packaged Windows demo already includes a local launcher and uses the local API.

## Create a font

1. Choose English or Turkish. Write one dark capital on white paper for each input.
2. Upload the four images in A–D order, draw each letter or use the camera where available. Use one image per letter.
3. Choose Fast or Quality, optionally enter a family name and select Create font.
4. Preview a sentence such as “Çığ, Şule, Özgür ve İpek! 123”. Check the accents and replace any letter that needs correction.
5. Download the files before closing the page. Stop the local server with Ctrl+C in the terminal.

## Results and reading controls

- TTF saves a reusable font. PNG saves a single character. ZIP collects all 74 character images.
- The preview offers reading profiles, spacing, contrast, side-by-side comparison and line focus. The browser can remember reading preferences.
- Export a styled passage as a PDF or PNG to keep its appearance. The reading controls leave the TTF unchanged.

## How generation works

Pillow, OpenCV and NumPy prepare and centre the ink. A pretrained PyTorch encoder extracts style features from the four references. A decoder combines these features with the identity of each target character. The model runs inference without retraining for each writer.

With A–D retained, the model predicts 22 other capitals, 26 lowercase letters and 10 digits. The engine derives 12 additional Turkish forms from base glyphs, giving 74 letters and digits in total. FontTools builds the TrueType outlines, Unicode mappings and spacing. Four samples cannot capture every detail of a writer’s unseen letters.

## Code and deployment

- app.py uses Starlette to validate inputs, queue generation requests and return files. The API provides GET /ready and POST /generate.
- engine.py handles preprocessing, inference, glyph correction and font export.
- index.html contains the HTML, CSS and JavaScript interface.
- requirements.txt lists direct dependencies for the local demo. The Dockerfile describes the separate server deployment.

For the hosted application, Vercel serves the frontend built by vercel.json and Render runs the Python service. The web manifest defines the application identity and icons. The service worker caches static files so the input screen can reopen offline. Hosted font generation requires a connection and sends the reference images to the server.

For server deployment, set MODEL_PATH to a mounted weights file or configure HF_TOKEN privately for read access to Elifyyn/harf-model using the Docker image. Keep credentials out of the project files.


## Installation on mobile devices

In a supported Chromium browser, select Install Harf Studio when offered. On iPhone, open the site in Safari and choose Share, then Add to Home Screen.

The API runs one generation task at a time to limit memory use. For a different host, configure WEB_ORIGIN on the server and update the API address in index.html.
