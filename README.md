# Real-Time Facial Expression Recognition

A real-time facial expression classification system combining a fine-tuned YOLO11n face detector with a custom CNN implemented in PyTorch. The system detects and tracks multiple faces in a webcam feed and classifies seven facial expression categories.

**Scope:** This system classifies **facial expressions, not emotions**. 

**Status:** In development, with ongoing experimentation focused on improving per-class recall, reducing inter-class confusion and increasing robustness during live inference.

![React](https://img.shields.io/badge/React-BDEBFF?style=flat&logo=react&logoColor=172B4D)
&nbsp;
![PyTorch](https://img.shields.io/badge/PyTorch-BDEBFF?style=flat&logo=pytorch&logoColor=172B4D)
&nbsp;
![FastAPI](https://img.shields.io/badge/FastAPI-BDEBFF?style=flat&logo=fastapi&logoColor=172B4D)

## Demo

<p align="center">
  <img src="docs/demo2.gif" alt="Single-user demonstration" width="650"><br>
  <em>Real-time facial expression classification</em>
</p>

<p align="center">
  <img src="docs/demo1.gif" alt="Application interface" width="650"><br>
  <em>Application interface</em>
</p>

<p align="center">
  <img src="docs/demo3.gif" alt="Two-user demonstration" width="650"><br>
  <em>Multi-face detection and simultaneous classification</em>
</p>

## Results

**Facial expression classification:** Accuracy of the selected CNN (AdamW with cosine annealing) on held-out test images of facial expressions. Results are reported separately for RAF-DB (curated facial images) and AffectNet (internet-sourced images showing expressions in varied, real-world contexts) to assess generalisation across datasets.

| Test dataset | Images | Accuracy |
| ------------ | -----: | -------: |
| RAF-DB | 3,068 | 81.91% |
| AffectNet | 2,389 | 70.87% |
| **Combined** | **5,457** | **77.08%** |
 
**Face detection (fine-tuned YOLO11n)**: Achieved **0.993 precision**, **0.950 recall** and **0.989 mAP50**. 

### Model evaluation

- **Per-class performance:** Combined recall ranged from 91.73% for Happiness to 55.72% for Disgust.
- **Inter-class confusion:** Confusion matrix analysis identified notable overlap between Fear and Surprise (15.6% of Fear samples predicted as Surprise), Anger and Disgust (14.0%), and Sadness and Neutral (13.4%).

<p align="center">
  <img src="docs/confusion_AdamW_cosine.png" alt="Normalised confusion matrix for the AdamW cosine annealing model" width="350"><br>
  <em>Normalised confusion matrix (rows: true labels; columns: predicted labels)</em>
</p>

- **Class balancing:** Weighted oversampling increased macro recall from 72.4% to 73.55%, improving recall for Anger (+7.09 percentage points), Disgust (+4.99) and Fear (+4.49), with a small reduction in overall accuracy.
- **Live inference:** Informal webcam testing revealed a tendency towards Sadness predictions, difficulty triggering Neutral and Fear. These observations highlight the gap between benchmark performance and real-world inference.

## Technical implementation

- **Dataset engineering:** constructed a 32,833-image dataset from RAF-DB and AffectNet, removing 107 cross-split duplicates using SHA-256 pixel hashing.
- **Model development:** Designed and trained a CNN with four convolutional layers from scratch for seven-class facial expression classification. Fine-tuned YOLO11n through transfer learning for face detection.
- **Experimental evaluation:** Compared optimisation strategies, class balancing approaches and temporal architectures. Evaluated a CNN + GRU model on unseen actors, achieving 50.28% test accuracy.
- **Optimisation:** AdamW with cosine annealing improved combined accuracy from 74.51% to 77.08% and macro recall from 68.7% to 72.4%.
- **Real-time deployment:** Developed a FastAPI inference service with multi-face tracking and five-frame probability averaging.

### Future work

Investigate inter-class confusion and live prediction bias through targeted data augmentation, class balancing and evaluation across different subjects and lighting conditions.

[Full ML documentation](docs/ml.md)
