# Deployment

Both deployments perform real inference from previously trained weights. The dashboard never launches training. The shipped pilot checkpoint pair for each seed is lightweight enough to include in Git, and the data download is only needed for training or evaluation.

## Streamlit Community Cloud

1. Create a public GitHub repository containing this source tree, including `runs/pilot`, `requirements.txt` and `.streamlit/config.toml`.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and authorize GitHub access. Select **Create app**, choose the repository and its main branch, and set the entry point to `app.py`.
3. Set Python 3.12 in advanced settings. The default CPU checkpoint directory is `runs/pilot`. Use an environment-specific configuration or a packaged entry point to select a different run using `VISIONROBUST_RUN`.
4. Deploy and wait for dependency installation. Open **Interactive Vision Lab** in a signed-out browser, classify a bundled test image, and confirm the baseline and augmented classes and confidence scores appear for both clean and degraded inputs. Open **Explainability Lab** and verify four overlays are available.
5. If you include full-width multiple-seed runs, consider the host's memory, file size and startup limits before selecting the artifact directory. Streamlit caches checkpoints by path and file version. For large checkpoints, use a larger host or export selected models.

Community Cloud is the preferred native deployment since it serves the exact OpenCV corruptions and PyTorch model from the research code. It requires access to a GitHub repository and a Community Cloud account. The supplied static alternative needs only file hosting.

## Static ONNX deployment

Build locally after installing runtime and export dependencies.

```bash
python -m pip install -r requirements.txt -r requirements-export.txt
mkdir -p work/ort
npm pack onnxruntime-web@1.23.2 --pack-destination work/ort
tar -xzf work/ort/onnxruntime-web-1.23.2.tgz -C work/ort
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfile
for asset in ('LICENSE', 'ThirdPartyNotices.txt'):
    files = distribution('onnxruntime').files
    match = next(f for f in files if str(f) == f'onnxruntime/{asset}')
    copyfile(match.locate(), Path('work/ort/package') / asset)
PY
python export_web.py --run runs/pilot --out dist --ort-assets work/ort/package
git archive --format=zip --prefix=VisionRobust/ -o dist/data/VisionRobust-source.zip HEAD
python -m http.server 8502 --directory dist
```

When working from a source archive, replace the `git archive` line by copying that archive into `dist/data/VisionRobust-source.zip`. Start with a fresh `dist` directory if replacing an earlier export. To publish, serve the entire `dist` directory over HTTPS from a static host. Use a host that serves JavaScript modules and WebAssembly, with `.mjs` as JavaScript and `.wasm` as `application/wasm`. No cross-origin isolation is needed because the app uses one WASM thread. The bundled npm files are from ONNX Runtime Web 1.23.2 and the license and notices are shipped alongside them. The browser downloads model weights on demand and performs all upload processing and inference locally.

To verify predictions, select the first bundled image and compare the clean prediction for each seed to `dist/data/export_parity.json`. That file records logits checked against the PyTorch checkpoints. Confirm that switching the input causes freshly computed model output and that all four overlays are generated in the Explainability Lab. The static application uses browser-native corruptions. Use Streamlit to reproduce the OpenCV inputs interactively.

### GitHub Pages

Publish the contents of `dist` at the root of a dedicated `gh-pages` branch, including `.nojekyll`. In **Settings → Pages**, select **Deploy from a branch**, then **gh-pages** and **/(root)**. The site uses relative paths for assets and inference, including when served from a repository subpath. Stamp the destination into the canonical and social tags before publishing, for example:

```bash
python prepare_web.py --out dist --site-url https://OWNER.github.io/REPOSITORY/
```

`prepare_web.py` updates the interface, documentation links, and metadata of an existing export. It leaves the ONNX weights and measured benchmark artifacts intact. Pass the same `--site-url` to `export_web.py` when creating a fresh export.

### Vercel

For automatic production deployments of this repository, connect it to the existing VisionRobust Vercel project and select `main` as the production branch. Use the repository root and the **Other** framework preset. The root `vercel.json` skips the default install step, runs `sh scripts/build-vercel.sh`, and publishes `dist`. The script exports the checkpoints and benchmark from the current commit and checks ONNX outputs against PyTorch before publishing.

A Vercel account can also deploy a prebuilt static export. From an authenticated Vercel CLI session, run `vercel --prod` from the `dist` directory, or import the repository’s generated `gh-pages` branch. Use the **Other** framework preset with no build command and the repository root as the output directory. Use the project’s production URL in `--site-url`, including the trailing slash. Test the production URL while signed out and keep Deployment Protection disabled for the public site. ONNX inference uses WebAssembly in the browser, so no Vercel Functions or server-side PyTorch are required.
