
# 🎬 Deep Learning Video Caption Generator

A real-time video captioning system built with Django that automatically generates
natural language descriptions for uploaded videos using deep learning.

> ⚠️ **Note on Computational Limitations:** This project was developed under significant
> hardware constraints. Due to limited computational power, the custom LSTM model was
> trained on only 200 videos (a small subset of the MSVD dataset), which directly results
> in low accuracy and incomplete captions. To compensate, the pretrained **BLIP**
> (Bootstrapping Language-Image Pre-training) model by Salesforce was integrated as the
> primary caption generator — since it was pretrained on a massive dataset and produces
> accurate, descriptive captions without requiring expensive local training.

---

## 🧠 How It Works

The system uses a three-stage deep learning pipeline:

1. **MobileNetV2 (CNN)** — Samples frames from the uploaded video and extracts a
   1280-dimensional visual feature vector per frame, averaged into a single video representation
2. **LSTM (RNN)** — A custom-trained recurrent model that attempts next-word prediction
   for caption generation, trained on the MSVD dataset
3. **BLIP (Vision-Language Model)** — A large pretrained model by Salesforce that generates
   the final, high-quality caption using beam search. This is the primary output shown to users.

> The LSTM output is logged server-side for comparison. If BLIP fails, LSTM acts as fallback.

---

## ⚙️ Why BLIP Was Needed

Training a caption model from scratch requires:
- Large datasets (MSVD has ~1,970 videos, ~80,000 captions)
- Significant GPU memory and compute time
- Multiple training runs for hyperparameter tuning

Due to hardware limitations, the LSTM in this project was only trained on **200 videos**
over **30 epochs**, producing a final training loss of **2.70** — which results in short,
incomplete captions like *"tasting a"* instead of full descriptions.

BLIP solves this by bringing pretrained knowledge from large-scale vision-language data,
generating captions like *"a person is cutting vegetables on a cutting board"* for the
same video — with no additional training required.

| Model | Output Example | Quality |
|-------|---------------|---------|
| LSTM (custom) | "tasting a" | ❌ Incomplete — limited by small training set |
| BLIP (pretrained) | "a person is cutting vegetables on a cutting board" | ✅ Accurate and descriptive |

---

## ✨ Features

- 🎥 Drag-and-drop video upload interface
- ⚡ Real-time processing pipeline with live status updates
- 📁 Supports MP4, AVI, MOV, MKV (up to 100MB)
- 🗄️ Caption history stored in SQLite database
- 📊 Model analytics dashboard (training loss graph, LSTM vs BLIP comparison)

---

## 🗂️ Project Structure
videocaption/
├── captions/                        # Django app — models, views, caption logic
│   ├── templates/                   # HTML frontend (index, analytics)
│   ├── views.py                     # Core ML pipeline
│   ├── models.py                    # Database models
│   └── AllVideoDescriptions.txt     # MSVD caption annotations
├── videocaption/                    # Django project settings
├── requirements.txt
├── manage.py
└── Video_Caption_Generation_Documentation.pdf
---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- pip
- ~2GB free disk space (for BLIP model weights)
- Internet connection (for BLIP auto-download on first run)

### Steps

``````bash
# 1. Clone the repository
git clone https://github.com/pratham195/Deep-Learning-Video-Caption-Generator.git
cd Deep-Learning-Video-Caption-Generator

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the MSVD Dataset ⬇️
# The videos folder is NOT included in this repo due to size (~8GB)
# Download from: https://www.cs.utexas.edu/users/ml/clamp/videoDescription/
# Extract and place all video files inside the videos/ folder
# The captions file (AllVideoDescriptions.txt) is already included in the repo

# 5. Run migrations
python manage.py migrate

# 6. Start the server
python manage.py runserver
``````

Open `http://127.0.0.1:8000` in your browser.

> 💡 **First Run:** The BLIP model (~1.88 GB) will be automatically downloaded
> via Hugging Face Hub. This only happens once — subsequent runs will be faster.

---

## 📦 Dataset

This project uses the **Microsoft Research Video Description Dataset (MSVD)**.

| Property | Details |
|----------|---------|
| Total Videos | ~1,970 |
| Total Captions | ~80,000 |
| Captions per Video | ~40 (average) |
| Videos used in this project | 200 (hardware limitation) |
| Captions used | 5 per video (~14,000 training sequences) |
| Video format | .avi |
| Caption format | AllVideoDescriptions.txt |

> 📥 Download: https://www.cs.utexas.edu/users/ml/clamp/videoDescription/
> Place downloaded videos in the `videos/` folder before running the project.

---

## 📊 LSTM Training Performance

| Epoch | Training Loss |
|-------|--------------|
| 5 | 4.78 |
| 10 | 4.34 |
| 15 | 3.72 |
| 20 | 3.18 |
| 25 | 2.86 |
| 30 | 2.70 |

Loss decreased consistently across all 30 epochs, confirming the model learned
patterns — however the small dataset size directly caps the quality of generated captions.

---

## ⚠️ Limitations

- LSTM trained on only 200 videos due to hardware constraints — output captions are incomplete
- BLIP model requires ~1.88 GB of storage for pretrained weights
- No temporal motion modelling across frames (frames are averaged, not sequenced)
- System depends on BLIP for any production-quality output

---

## 🚀 Future Work

- Train LSTM on the full MSVD dataset or larger alternatives like MSR-VTT
- Replace frame averaging with a Video Transformer for temporal understanding
- Add quantitative BLEU score evaluation dashboard
- Support multi-language caption generation

---

## 🛠️ Tech Stack

### 🔙 Backend
![Django](https://img.shields.io/badge/Django-092E20?style=for-the-badge&logo=django&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

### 🤖 Deep Learning
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

### 👁️ Computer Vision
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

### 🗄️ Database
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

### Models Used
| Model | Role | Source |
|-------|------|--------|
| MobileNetV2 | Visual feature extraction (CNN) | TorchVision pretrained |
| LSTM (custom) | Sequence modelling (RNN) | Trained on MSVD subset |
| BLIP | Final caption generation | Salesforce via Hugging Face |

---

## 📄 Documentation

See [`Video_Caption_Generation_Documentation.pdf`](./Video_Caption_Generation_Documentation.pdf)
for full project documentation including system architecture, data description, screenshots, and results.

