# Deploy RallyIQ on Streamlit Community Cloud

This repository is structured for Streamlit Community Cloud. The app entry point is `app.py`; dependencies are declared in `requirements.txt`; the runtime configuration is under `.streamlit/config.toml`.

## Deploy

1. Sign in to https://share.streamlit.io/ using the GitHub account that owns this repository.
2. Select **Create app**.
3. Choose repository `rithikmall12709-collab/RallyIQ`, branch `main`, and main file path `app.py`.
4. In Advanced settings, select Python 3.14.
5. Deploy. Streamlit installs `requirements.txt` and launches the app.
6. Open the generated public URL in a private/incognito browser window and run the smoke test below.

## Publish the static portfolio page

The repository also contains a self-contained portfolio page at `docs/index.html`.

1. Open the repository on GitHub and select **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**.
3. Choose branch `main` and folder `/docs`, then save.
4. GitHub Pages will publish the project page at `https://rithikmall12709-collab.github.io/RallyIQ/` once the first deployment completes.

This static portfolio page is separate from the Streamlit app. The Streamlit app still needs its own Community Cloud deployment.

## Smoke test

- Open the landing screen.
- Upload an MP4 clip of no more than 50 MB and 45 seconds.
- Verify that the preview and coordinate grid render.
- Enter the four singles-court corners in near-left, near-right, far-right, far-left order.
- Confirm that the green outline follows the singles-court lines.
- Run analysis with CPU and 8–12 FPS first. If TrackNet is installed, try 24–30 FPS.
- Verify that the five summary metrics render.
- Open each tab and download the events CSV, tracks CSV, summary JSON, and annotated MP4.
- Repeat with a second clip and check that an earlier upload is not exposed in the new session.

## Resource and privacy notes

RallyIQ loads PyTorch/Ultralytics and decodes video on the server. Use short clips and CPU/4 FPS for the public demo. Streamlit Community Cloud resource limits are shared and can change; resource exhaustion may cause the app to slow down or stop responding. See https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app.

Hosted uploads are processed on the host and written to temporary storage. The app provides a manual control to delete the active session's upload and generated analysis files. When a new Streamlit session starts, it also makes a best-effort pass to remove top-level temporary upload/result entries older than 24 hours. This is **not** a background cleanup service or a guaranteed deletion schedule; a long-lived session may retain its files until another session starts or the user deletes them manually. Streamlit Community Cloud may also discard ephemeral files on restart. Do not upload private footage or recordings without permission, and do not use this prototype for confidential footage.

## If deployment fails

1. Open the app's **Manage app → Logs** view.
2. Check dependency installation first; the first startup installs PyTorch and Ultralytics.
3. If the app exceeds memory, do not repeatedly retry long clips. Reboot once, then lower the clip resolution, duration, and sampling rate.
4. Do not switch to a 512 MB Render free instance for this workload: it is likely to run out of memory with the ML dependencies. Render's current free web services have 512 MB RAM; a larger paid tier is required for a more realistic Render deployment.
