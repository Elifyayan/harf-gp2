# Generative Font Designer · Harf Studio

[Open Harf Studio](https://harf-gp2.vercel.app/) on a phone or computer. Upload or draw A, B, C and D to generate 74 letters and digits, including Turkish forms. Download a TrueType font or individual PNGs, or export a styled passage as PDF or PNG.

## Installation and offline use

In a supported Chromium browser, use Install Harf Studio when offered. On iPhone, open the site in Safari and choose Share → Add to Home Screen. Once cached, the input screen can reopen offline. Generating a font requires a server connection. The service worker caches only the interface, manifest and icons. Download your results before closing the page.

## Deployment

Vercel builds the static frontend using vercel.json. The frontend calls the Render API at https://harf-gp2.onrender.com. The Docker image serves the API and the same frontend on port 10000. Set HF_TOKEN as a private environment secret with read access to Elifyyn/harf-model, or set MODEL_PATH to a mounted font_generator.pth. Keep credentials, model weights and personal handwriting samples out of Git.

The API exposes GET /ready and POST /generate. A single worker serialises inference to limit memory use. When changing hosting domains, update the API location in index.html and the WEB_ORIGIN environment variable together.
