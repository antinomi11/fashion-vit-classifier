# Fashion AI — Streamlit Community Cloud

## 1. Add the trained model

Copy the contents of your local folder:

`artifacts_full/model/`

into this repository folder:

`artifacts/model/`

The repository should contain at least:
- `app.py`
- `requirements.txt`
- `artifacts/model/config.json`
- `artifacts/model/preprocessor_config.json`
- `artifacts/model/model.safetensors`

## 2. Push to GitHub

Create a new **public** GitHub repository (for example `fashion-vit-classifier`), then upload these files and the model folder. The model weights are about 22 MB.

Do not upload `.venv`, the Fashion-MNIST raw dataset, access tokens, or cache folders.

## 3. Deploy

1. Sign in at https://share.streamlit.io/ with GitHub.
2. Authorize Streamlit to access the public repository.
3. Choose **Create app**.
4. Select the repository, branch `main`, and entrypoint `app.py`.
5. In advanced settings, select Python 3.12 if the option is available.
6. Deploy. Streamlit Community Cloud provides a `*.streamlit.app` URL.

The app runs inference on CPU in the cloud; the local RTX 5070 is not needed for deployment.
