# Faceprint — User Guide

## Starting Faceprint
1. On first installation, run `scripts\setup.bat` once to configure Python, frontend packages, and official pretrained models.
2. Double-click **`Faceprint.bat`** in the project folder. Faceprint starts locally and opens **http://127.0.0.1:8000/** in your default browser.
3. Run **`scripts\stop.bat`** when finished to stop the local server cleanly.

## Enrolling Your Face (`Add your face`)
1. Enter a display name and read/check the local privacy consent box.
2. Allow camera access when prompted by your browser.
3. Position your face inside the centered oval guide and follow the gentle instructions (`Center`, `Left`, `Right`, `Up`, `Down`).
4. Progress advances only when clear, non-redundant frames are accepted. No raw photographs are saved.
5. To enroll additional sessions later (recommended for evaluating recognition across different lighting/days), go to **Settings → Participants → Add session**.

## Recognizing a Face (`Recognize`)
1. Click **Start camera**.
2. Faceprint compares the live frame against saved participant profiles and stabilizes the match across consecutive frames.
3. Unrecognized or ambiguous faces are reported honestly rather than forced to the closest name.

## Comparing Two Faces (`Compare`)
- Select **Photo**, **Camera**, or **Profile** independently for each slot and click **Compare faces**.
- Images are analyzed strictly in memory and never saved.

## Exploring Face Universe (`Universe`)
- Orbit, zoom, and pan across real 2D/3D PCA projections of your enrolled samples.
- Switch color modes (`Identity`, `K-Means`, `DBSCAN`, `Hierarchical`, `Head pose`, `Quality`, `Session`).
- Click any sample to open the inspector and click **Find nearest samples** to compare real 128-D cosine similarity against projected 3D distance.
- Click a legend chip to highlight a group and focus the camera.
- Use **How does this work?** for a concise visual explanation.

## Reviewing Insights (`Insights`)
- Open tabs: **Overview**, **Data quality**, **Clustering**, **Model performance**, and **Verification**.
- Click **Run analysis** after adding new enrollment sessions to refresh cached metrics.

## Settings, Privacy & Backups (`Settings`)
- Switch between **Light**, **Dark**, and **System** appearance themes.
- Rename or permanently delete participant profiles under **Participants**.
- Expand **Advanced** to inspect backend health, hardware specs, database integrity, model verification, and installed packages.
- Local SQLite backups are stored in `%LOCALAPPDATA%\FACEPRINT\backups\` (outside OneDrive). Note that older backups retain snapshots from when they were created until you delete those backup files manually.
