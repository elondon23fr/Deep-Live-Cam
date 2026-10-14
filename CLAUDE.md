# CLAUDE.md

Guide pour Claude Code (et pour moi) sur ce dépôt : **Deep-Live-Cam** (fork `elondon23fr/Deep-Live-Cam` de `hacksider/Deep-Live-Cam`), utilisé pour le face-swap en direct du personnage des lives TikTok — l'image sort vers **TikTok LIVE Studio** via **OBS Virtual Camera**.

---

## 🚀 Lancement

```bat
lancer-deeplive.bat
```

⚠️ **Toujours passer par `lancer-deeplive.bat`.** Il définit, *avant* le démarrage de Python :

```bat
set KMP_BLOCKTIME=0
set OMP_WAIT_POLICY=PASSIVE
set OMP_NUM_THREADS=6
```

Sans ces variables, l'Intel OpenMP de torch (`torch/lib/libiomp5md.dll`) garde ~13 threads en **attente active à 100 %** (il spinne 200 ms après chaque calcul, et le live en lance un toutes les ~33 ms) → **~65 % du CPU brûlé pour rien**, saccade de la vidéo du personnage dans TikTok Live Responder. Mesuré le 15/10/2026 : 65 % → **2 %** du CPU avec le lanceur.
Les définir depuis Python (`os.environ` dans `modules/core.py`) **n'a aucun effet** — même le `OMP_NUM_THREADS=6` d'upstream y est ignoré (torch démarre avec 14 threads).

### Réglage recommandé pour le live (cadre « Camera »)

| Réglage | Valeur | Pourquoi |
|---|---|---|
| Select Camera | **Logi C270 HD WebCam** | ⚠️ jamais « OBS Virtual Camera » (c'est la sortie — voir plus bas) |
| Resolution | 640 x 480 ou 960 x 540 | la C270 donne 960x544 en MJPG |
| Det size | 320 (160 possible) | taille d'entrée de la détection de visage |
| FPS | **30** | 60 double la charge |
| Bouton | **Virtual Cam** | Live + sortie OBS Virtual Camera |

Le **masque de bouche** repart désactivé à chaque lancement (choix upstream dans `load_switch_states`) : le réactiver à la main.

---

## 🛠️ Installation (depuis zéro)

- **Python 3.11 obligatoire** (onnxruntime-gpu 1.26 n'existe pas pour 3.10). Python utilisé : `C:\Users\elond\AppData\Local\Programs\Python\Python311`.
- **insightface doit être compilé** : lancer pip *dans l'environnement MSVC*, sinon erreur `Unable to find a compatible Visual Studio installation` (pip ne trouve pas seul les Build Tools 2022 pourtant installés).

```bat
"C:\Users\elond\AppData\Local\Programs\Python\Python311\python.exe" -m venv venv
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
set DISTUTILS_USE_SDK=1
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python.exe -m pip install onnxruntime-gpu==1.26.0
```

- **Modèles** dans `models/` (gitignorés) : `inswapper_128.onnx`, `inswapper_128_fp16.onnx`, `GPEN-BFR-256.onnx`, `GPEN-BFR-512.onnx`. Les autres (`gfpgan-1024.onnx`, buffalo_l d'insightface) se téléchargent au premier usage.
- **OBS Studio** doit être installé (driver « OBS Virtual Camera » utilisé par `pyvirtualcam`, backend `obs`).
- Versions validées (15/10/2026) : torch 2.11.0+cu128, onnxruntime-gpu 1.26.0, PySide6 6.12, opencv 4.14, numpy 2.4, pyvirtualcam 0.15, RTX 5080 (CUDA EP actif).

---

## ✨ Ajouts maison (branche de travail, par rapport à upstream)

| Ajout | Où | Détail |
|---|---|---|
| **Bouton Virtual Cam** | `modules/ui.py` (`_build_camera_card`, `_on_live`, `WebcamPreviewWindow`, `_ProcessingWorker._send_to_vcam`) | Même pipeline que Live ; chaque frame traitée est aussi envoyée en **pleine résolution** (avant le redimensionnement de la Preview) à OBS Virtual Camera, au format **BGR** (pas de `cvtColor`). Ouverte après `cap.start()` (taille/fps réels), fermée dans `closeEvent` **après** l'arrêt des workers. Fonctionne aussi en Map Faces (passe par `LiveMapperDialog`). Échec d'ouverture du driver → message clair, pas de repli silencieux. |
| **Garde anti-boucle** | `MainWindow._on_live` | Refuse Virtual Cam si l'entrée choisie est « OBS Virtual Camera » : lire sa propre sortie donne de la **neige colorée** dans la Preview. |
| **Sélecteur FPS 30/60** | `modules/globals.py` (`capture_fps`), `ui.py` (`cb_fps`, `save/load_switch_states`) | Upstream forçait 60 fps au démarrage du Live. Défaut 30, persisté dans `switch_states.json`. |
| **Lanceur** | `lancer-deeplive.bat` | `cd /d %~dp0` + variables OpenMP (voir plus haut) + `--execution-provider cuda`. |
| `pyvirtualcam>=0.11.0` | `requirements.txt` | |

Historique : ces ajouts existaient sur l'ancienne version customtkinter (Deep-Live-Cam-1, supprimée le 15/10/2026, archivée sur la branche `archive/deep-live-cam-1` du fork). Ils ont été **réécrits** pour l'interface PySide6, pas fusionnés.

---

## 🔄 Mettre à jour depuis upstream

```bash
git fetch upstream
git merge upstream/main      # conflits probables dans modules/ui.py (zone caméra / workers)
```
Après chaque mise à jour, vérifier : bouton Virtual Cam présent, `capture_fps` toujours lu par `WebcamPreviewWindow` (upstream y codait `60` en dur), tests verts, CPU bas avec le lanceur.

Remotes : `origin` = fork `elondon23fr/Deep-Live-Cam`, `upstream` = `hacksider/Deep-Live-Cam`.

---

## 🧪 Tests

```bash
set QT_QPA_PLATFORM=offscreen
venv\Scripts\python.exe -m pytest -q tests
```
19 tests upstream (pytest à installer dans le venv). CI upstream : ruff + compilation Python (`.github/workflows/`).

Mesurer la charge réelle (PowerShell, live en cours) : CPU du processus `python.exe` de `Python311` lancé avec `run.py`. Cible : quelques %. Si ~60 % → le lanceur n'a pas été utilisé.

---

## 🏗️ Architecture (résumé)

- **Entrée** : `run.py` (ajoute `venv/Lib/site-packages/torch/lib` et `nvidia/*/bin` au PATH + `os.add_dll_directory` pour cuDNN — **ne pas casser ce bloc**) → `modules/core.py:run()` → `parse_args()` remplit `modules/globals.py` → `core.start()` (headless si `-s`/`-t`/`-o`) ou `ui.init().mainloop()`.
- **État global** : `modules/globals.py` est la source de vérité (chemins, options, `capture_resolution`, `det_size`, `capture_fps`…), lu/écrit directement par l'UI et les processeurs.
- **UI** : `modules/ui.py` en **PySide6** (Qt). Persistance des options dans `switch_states.json` (gitignoré). Traductions `locales/*.json` (`--lang`).
- **Live** : `WebcamPreviewWindow` = `VideoCapturer` (`modules/video_capture.py`, DirectShow + MJPG imposé à l'ouverture) → `_CaptureWorker` (QThread) → file → `_ProcessingWorker` (détection limitée à ~1 frame sur `round(fps*0.08)`, swap, enhancers, post-traitement, envoi Virtual Cam) → file → `QTimer` d'affichage.
- **Processeurs** : `modules/processors/frame/` — `face_swapper` (inswapper_128, graphe CUDA rejoué), `face_enhancer` (GFPGAN-1024), `face_enhancer_gpen256/512`.
- **Analyse visage** : `modules/face_analyser.py` (insightface buffalo_l ; `det_size` modifiable à chaud via `reset_face_analyser()`).
