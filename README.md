# STRUCTURA-GIS AI — independent-event research prototype v1

New project; do not overwrite the previous STRUCTURA-GIS. Windows: extract this folder to C:\STRUCTURA-GIS-AI. Open the folder in VS Code, then PowerShell:

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8001
```

Open http://127.0.0.1:8001 in Chrome. Internet and WebGL required for the Leaflet/Three.js CDN libraries, map tiles and external geographic data. External services are not bundled or guaranteed. Keep terminal running. No API key needed for the local machine learning model.

## Workflow
1. Zoom into the Philippines and click a location. Regional coordinate bounds are not a political boundary or land mask; verify land and legal status independently.
2. Retrieve regional elevation (49 samples, roughly 111 m spacing, 90 m DEM), PHIVOLCS fault lines (regional bounding-box query, not guaranteed complete), OSM rivers/streams (5 km query). Import WGS84 GeoJSON and document source/date if unavailable. Official hazard reports are manually documented or imported; no automatic extraction of hazard intensities. Elevation colors use local min/max. Fault distances are approximate local planar point-to-polyline distances to retrieved features only, not guaranteed nearest active fault. Empty results are not proof of absence. Copernicus GLO-90 via Open-Meteo (https://open-meteo.com/en/docs/elevation-api); PHIVOLCS active faults feature service (https://services1.arcgis.com/IwZZTMxZCmAmFYvF/ArcGIS/rest/services/Active_Faults/FeatureServer/0); OpenStreetMap contributors via Overpass. Satellite imagery Esri. Hazard assessment https://hazardhunter.georisk.gov.ph/.
3. Choose one of six geometries; equal-area normalization scales width and length. Rectangle defaults to 2:1 when nominal inputs equal. Height is stories times story height. Soil is metadata only.
4. Inspect the generated 3D schematic, rotate by dragging. The analytical model is a reduced-order floor-lumped bilinear shear/axial spring chain, not a full frame finite element model. Schematic perimeter beams/floors are not solved as separate members.
5. Run independent horizontal X earthquake, vertical Z earthquake, combined X/Z earthquake, or horizontal X wind. Each starts from a new zero incremental state. Earthquake: tapered synthetic sine acceleration. Wind: tapered nominal dynamic pressure using .613 V² and projected width; not a code design load. Animation shows actual computed floor translations with optional exaggeration. It includes the settling interval.
6. Residuals are only reported if integration converges and velocity/force checks pass after a 20 s quiet interval. Story colors show relative peak drift/axial deformation, not a calibrated damage classification or member fracture prediction.
7. Select five or six shapes and run the controlled comparison. Export CSV/JSON or print the technical report to PDF from Chrome. Generate 36 synthetic training scenarios and train the local Extra Trees regressor to estimate peak drift, residual drift and residual vertical displacement within training feature ranges. The 25% holdout MAE is a surrogate error estimate only, not field validation. Target already in training data is flagged. Identical runs are deduplicated. Training summaries persist in browser localStorage; export JSON to preserve them. Site selection and current display state are session-only.

## Engineering limitations and validation
- The solver uses implicit Newmark average acceleration and Newton iterations with bilinear kinematic hardening; identical parallel column springs per story and independent translational directions. Standardized assumed steel properties E=200 GPa, fy=250 MPa, 0.20 m solid square columns, 400 kg/m² floor mass, 2% hardening, nominal 5% fundamental damping. Approximate column placement uses outline vertices and interior points.
- Geometry affects column count and wind projected width, but torsion, diaphragm behavior, beam flexibility, gravity/P-delta, local instability, soil–structure interaction and topographic amplification are NOT modeled. The site and soil do NOT change the mechanics. No validated residual stiffness degradation, capacity, CRSI, damage probability or buildability. No real-world training labels. A near-zero residual does not establish safety. Do not use for actual design or construction decisions.
- For research claims about geometry, replace this reduced-order kernel with validated 3D nonlinear frame/soil models (e.g. OpenSeesPy), perform convergence and benchmark studies, verify material parameters and independent real hazard records, and validate the AI on held-out scenario groups and independent engineering data. No inferential claim from deterministic repetitions.
- Browser/CDN/external GIS API interactions need local verification. Automated tests verify internal computations and endpoints, not field accuracy.

## V1.1 site selection
White interface. Select exact point with live crosshair coordinates, or draw a study area by clicking corners in order and finishing the polygon. Area is a local planar approximation; not a cadastral survey. Spatial retrieval uses an interior reference point, not all locations in the polygon. Browser and external service verification remain required.

## V1.2 terrain and AI impact
The regional 7×7 DEM grid covers a square surrounding the reference point and expands to contain the drawn polygon, with at least 111 m sample spacing. Color by slope or elevation, rotate, zoom and adjust vertical exaggeration. Surface area is triangulated over the regional square, not the parcel. Yellow line is approximate parcel outline; white marker is the reference point. Terrain remains a geographic visualization, not a mechanical solver input. No soil volume or mass is inferred.
Step 5 colors animated floors and frame members by computed floor displacement, using the same maximum throughout the event. Peak response mode shows maximum story deformation ratio. Step 6 adds a separate AI story impact model trained for the same geometry, hazard type and number of stories. Generate 36 targeted scenarios and click Predict story impact. At least 20 distinct settled scenarios are required. Each prediction estimates four response ratios, with scenario holdout MAE; the highest story is relative response only, not damage. Zero response and ties are explicitly identified. The reduced-order model cannot distinguish members within a floor. Export JSON for the complete predictions and terrain metrics. FastAPI, Starlette and HTTPX versions are pinned to the tested compatible combination.
