# Classroom attendance project

This workspace contains three main implementations. Follow them in this order: the from-scratch models, the YOLO + OpenCV LBPH notebook, then the phone-photo V2 app.

Run commands from the project root in PowerShell unless a step says otherwise.

## Project layout

```text
datasets/
  faces/                 Enrollment, source, cropped, and test images
  face_boxes/            Small/manual detector-label set
  face_boxes_auto/       Larger detector set with train/validation images and labels
face_from_scratch/       Custom CNN detector, ArcFace recognizer, and review web app
YOLO+OPENCV+LBPHFR/      Live webcam notebook using YOLO + OpenCV LBPH
phone_photo_attendance_v2/ Phone-photo web app using pretrained InsightFace
phone_photo_attendance/  Older phone-photo prototype
```

The dataset is kept separately on Google Drive. Keep private face images and detector labels under `datasets/` locally; do not commit them to this repository.

## Project repository

Source code is hosted at [AI term project: classroom attendance](https://github.com/saidakrom2005/AI_term-project_class_room_attendance).

To get a fresh copy, run this in PowerShell from the directory where you want the project folder created:

```powershell
git clone https://github.com/saidakrom2005/AI_term-project_class_room_attendance.git
cd AI_term-project_class_room_attendance
```

## Download the dataset

Dataset download: [Open the shared Google Drive file](https://drive.google.com/file/d/1aJFw19nmANmpj4EfkhZckB4TJV1NF55W/view?usp=sharing).

1. Open the link in a browser and sign in to a Google account that has access. If Drive says you need permission, request access from the file owner.
2. Select the **Download** button. If Drive downloads a `.zip`, wait for it to finish.
3. In File Explorer, right-click the downloaded ZIP and choose **Extract All**.
4. Keep the dataset’s existing identity folders and filenames. Copy the extracted face-identity folders into `datasets/faces/`; the student recognizer expects one folder per identity, with that identity’s face images inside it.
5. If the download also contains detector images and YOLO label files, place those under `datasets/face_boxes_auto/` while preserving its existing `images/train`, `images/val`, `labels/train`, and `labels/val` structure. Do not mix detector labels into the identity folders.
6. Check the extracted files before training:

```powershell
python .\face_from_scratch\audit_data.py --root .\datasets\faces
```

The shared Drive link could not be inspected from this environment, so confirm the archive contents and any dataset license with its owner. Don’t replace existing folders until you have checked whether the archive contains duplicates or a different folder structure.

## 1. From-scratch detector, recognizer, and phone review app

This version trains its CNN detector and ArcFace recognizer from random initialization. YOLO was used only as an offline teacher to draft detector boxes; it is not loaded for inference. The existing detector and student-recognizer checkpoints are in `face_from_scratch/checkpoints/`.

### Install dependencies

```powershell
python -m pip install -r .\face_from_scratch\requirements.txt
```

### Check the data and train the student recognizer

The recognizer uses the three selected identity folders and makes a per-identity 70/15/15 train/validation/test split. If you need to retrain it:

```powershell
python .\face_from_scratch\audit_data.py --root .\datasets\faces
python .\face_from_scratch\train_recognition.py --data .\datasets\faces --identity-folders Student_A Student_B Student_C --epochs 50 --batch-size 32
```

Replace `Student_A Student_B Student_C` with the exact local identity-folder names from your private dataset.

Evaluate the held-out split saved with the checkpoint:

```powershell
python .\face_from_scratch\evaluate_recognition.py --data .\datasets\faces --checkpoint .\face_from_scratch\checkpoints\scratch_arcface_students.pt
```

The output checkpoint is `face_from_scratch/checkpoints/scratch_arcface_students.pt`. Uploading photos to the web app does not retrain either model.

### Train or evaluate the scratch detector

The prepared detector set is `datasets/face_boxes_auto/`. To retrain the detector:

```powershell
python .\face_from_scratch\train_detector.py --data-root .\datasets\face_boxes_auto --epochs 80 --image-size 320 --output .\face_from_scratch\checkpoints\scratch_detector_augmented.pt
```

Plot its current training history:

```powershell
python .\face_from_scratch\plot_training.py --history .\face_from_scratch\checkpoints\scratch_detector_augmented.history.csv
```

The older console log has only 42 of 80 epochs recorded; plot that partial log with:

```powershell
python .\face_from_scratch\plot_training.py --history .\face_from_scratch\checkpoints\epochs.txt
```

Evaluate the detector on its validation boxes:

```powershell
python .\face_from_scratch\evaluate_detector.py --data-root .\datasets\face_boxes_auto --checkpoint .\face_from_scratch\checkpoints\scratch_detector_augmented.pt --confidence 0.35 --iou 0.50
```

These validation boxes were drafted by YOLO, so this reports agreement with those labels. It is not a substitute for testing on independently checked classroom photos.

### Run photo inference or the phone review page

Process one photo with both scratch checkpoints. Replace the example path with a real classroom photo:

```powershell
python .\face_from_scratch\recognize_photo.py --image .\path\to\classroom_photo.jpg --detector-checkpoint .\face_from_scratch\checkpoints\scratch_detector_augmented.pt --recognizer-checkpoint .\face_from_scratch\checkpoints\scratch_arcface_students.pt
```

Start the phone-friendly professor review page:

```powershell
python .\face_from_scratch\server.py
```

Open the LAN address printed by the server on a phone on the same Wi-Fi. The page compares detected face crops with student reference images and downloads a corrected attendance CSV. A cosine score above 0.65 is an uncalibrated prototype suggestion, not a probability. The server has no login; use a trusted private network. Uploaded originals are deleted after processing, while review images and CSVs remain under `face_from_scratch/runs/` until removed.

## 2. YOLO + OpenCV LBPH webcam notebook

This is the live webcam experiment in `YOLO+OPENCV+LBPHFR/main.ipynb`. It reads two identity folders from `datasets/faces/` and writes `face_recognizer.yml` locally. Replace the example folder names in the notebook with the matching local folder names from your private dataset.

Open a terminal in the project root and install the notebook dependencies in the Python environment you plan to use with Jupyter:

```powershell
python -m pip install notebook ultralytics opencv-contrib-python numpy pillow
```

Place a compatible `yolov8m-face.pt` face detector weight file in the notebook folder (it is not included in Git), then open the notebook from its folder so the relative dataset paths resolve:

```powershell
Set-Location .\YOLO+OPENCV+LBPHFR
python -m notebook .\main.ipynb
```

In Jupyter, run the import cell, then run the LBPH training cell before the webcam recognition cell. The training cell saves `face_recognizer.yml`; the webcam cell opens camera 0. Stop it with the notebook interrupt button.

The notebook has an initial setup cell that uninstalls OpenCV packages. Skip that cell. `opencv-contrib-python` supplies `cv2.face`, which LBPH needs; avoid installing both `opencv-python` and `opencv-contrib-python` in the same environment.

## 3. Phone-photo attendance V2

V2 uses pretrained InsightFace detection/alignment and ArcFace embeddings. It does not use the scratch checkpoints and does not train per upload. The default roster is `datasets/faces/`; set `ATTENDANCE_ROSTER` if you want another enrollment folder.

Install dependencies and start the server from the project root:

```powershell
python -m pip install -r .\phone_photo_attendance_v2\requirements.txt
python .\phone_photo_attendance_v2\server.py
```

Open the printed phone URL on the same Wi-Fi. The server uses port 8767 by default; set a different port before starting if needed:

```powershell
$env:ATTENDANCE_PORT = "8768"
python .\phone_photo_attendance_v2\server.py
```

The first photo analysis downloads the InsightFace `buffalo_l` model pack (about 326 MB); later runs reuse it. The web page accepts two or three wide classroom photos, shows candidate matches for professor review, and exports `attendance_review.csv`. Similarity scores are ranking values, not probabilities. The app has no login, so keep it on a trusted private network and stop it with Ctrl+C when finished.

The released InsightFace model pack is restricted to non-commercial research use under its stated terms. Confirm those terms fit the intended project use before relying on V2.

## Data and evaluation notes

- `datasets/faces/` contains enrollment and source images. Enrollment images are not a held-out test set.
- The student-only scratch recognizer has 51 images across three identities. Treat recognition scores as provisional and report test-set counts with any metrics.
- For a fair classroom evaluation, use separate, consented photos from the intended room and camera. Measure missed faces, false matches, correction time, and behavior across lighting, angle, distance, and movement.
- Record dataset sources and licenses. Limit access to face images and define retention and a non-face attendance alternative before real use.

`phone_photo_attendance/` is an older phone-photo prototype; the main phone app documented here is V2.
