# Motorcycle Helmet Detection Using Deep Learning

## Project Overview

This project develops an AI-based motorcycle helmet detection system using deep learning and YOLO object detection models.

The system aims to identify motorcycles and helmet-related categories from images to support road safety monitoring.

Three YOLO models were trained and evaluated:

- YOLOv8n
- YOLOv9t
- YOLO11n

## Dataset

The project uses the EdgeVision Dataset (Version 1), obtained from Mendeley Data.

- Dataset: 2,392 images
- Classes:
  - BikeWithRider
  - NoHelmet
  - Helmet
- Training: 70%
- Validation: 20%
- Testing: 10%

Dataset source: https://data.mendeley.com/datasets/j82bnw7gsr/1

## Model Evaluation

The three models were evaluated using the same independent test dataset.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 92.83% | 88.15% | 93.74% | 68.59% |
| YOLOv9t | 92.77% | 88.22% | 92.94% | 69.15% |
| YOLO11n | 95.07% | 87.50% | 93.89% | 68.93% |

YOLOv9t was selected for deployment based on the comparative evaluation and deployment requirements.

## Dashboard

The project includes an interactive web application developed using Streamlit.

Dashboard features:

- Upload motorcycle images.
- Adjust the confidence threshold.
- Perform object detection using YOLOv9t.
- Display detected objects with bounding boxes and class labels.
- Show confidence scores and detection summaries.
- Display inference time.
- Download detection results.

**Live Dashboard:** https://motorcycle-helmet-detection.streamlit.app

## Repository Structure

- `app.py` – Streamlit application source code.
- `best.pt` – Trained YOLOv9t model checkpoint used by the dashboard.
- `requirements.txt` – Python dependencies.
- `packages.txt` – Additional deployment dependencies.
- `README.md` – Project documentation.

## Installation and Execution

1. Clone the repository:

```bash
git clone https://github.com/s231020008-1-latif/motorcycle-helmet-detection.git
```

2. Navigate to the project directory:

```bash
cd motorcycle-helmet-detection
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Training and Experimental Resources

The training notebooks, model checkpoints, and experimental evaluation files are available through Google Drive.

**Google Drive:** https://drive.google.com/drive/folders/1Y7-tSSODvtJurIdzyT8QTU5grjDiIZXu?usp=sharing

**Google Colab Notebook:** https://colab.research.google.com/drive/1JepRbcJN8r6mUUn8HSQKW1r5Ic9ysjT2?usp=sharing

## Technologies Used

- Python
- YOLOv8, YOLOv9, and YOLO11
- Ultralytics
- PyTorch
- Streamlit
- Google Colab
- Google Drive

## Author

Abdulatif Mohammed 

Universiti Malaysia Perlis (UniMAP)

Course: IMJ41203 – Artificial Intelligence
