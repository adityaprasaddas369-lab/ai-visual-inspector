\# AI Visual Inspector



An end-to-end industrial computer vision system for automated

manufacturing defect detection using PyTorch, ResNet18,

Explainable AI, Streamlit and FastAPI.



\## Project Overview



AI Visual Inspector classifies manufactured metal casting

components as acceptable or defective.



The project combines deep learning, transfer learning,

model benchmarking, explainable predictions, an interactive

dashboard and REST API engineering.



\## Key Achievements



\- 92.82% independent test accuracy

\- 95.73% defect detection recall

\- 92.45% macro F1 score

\- 0.9783 ROC-AUC

\- 82.14% reduction in missed defects compared with the CNN baseline

\- Seven successfully passed automated API tests

\- CPU-based model training and inference

\- Interactive Grad-CAM visual explanations



\## Model Performance



Evaluated on 195 held-out test images.



| Metric | Custom CNN | ResNet18 |

|---|---:|---:|

| Test Accuracy | 82.05% | 92.82% |

| Macro Precision | 82.21% | 92.90% |

| Macro Recall | 83.55% | 92.09% |

| Macro F1 Score | 81.90% | 92.45% |

| Defect Recall | 76.07% | 95.73% |

| ROC-AUC | 0.9282 | 0.9783 |

| Missed Defects | 28 | 5 |

| False Positive Alarms | 7 | 9 |



ResNet18 achieved a 10.77 percentage-point improvement

in test accuracy and reduced missed defects by 82.14%

compared with the custom CNN baseline.



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Casting Image Dataset] --> B\[Data Preparation]

&#x20;   B --> C\[SHA-256 Duplicate Checking]

&#x20;   C --> D\[Stratified Dataset Splitting]

&#x20;   D --> E\[Custom CNN Training]

&#x20;   D --> F\[ResNet18 Transfer Learning]

&#x20;   E --> G\[Independent Model Evaluation]

&#x20;   F --> G

&#x20;   F --> H\[Saved Model Checkpoint]

&#x20;   H --> I\[Streamlit Dashboard]

&#x20;   H --> J\[FastAPI REST API]

&#x20;   I --> K\[Grad-CAM Explainability]

&#x20;   J --> L\[Automated API Testing]

```



\## Technology Stack



| Category | Technology |

|---|---|

| Programming | Python 3.12 |

| Deep Learning | PyTorch, TorchVision |

| Computer Vision | CNN, ResNet18 |

| Machine Learning | Scikit-learn |

| Data Processing | NumPy, Pandas |

| Visualisation | Matplotlib |

| Explainable AI | Grad-CAM |

| Frontend | Streamlit |

| Backend | FastAPI |

| API Server | Uvicorn |

| Testing | Pytest, HTTPX |

| Version Control | Git, GitHub |



\## Dataset



The project uses 1,300 unique industrial casting component

images, classified into acceptable and defective categories.



\### Dataset Distribution



| Dataset Split | Acceptable | Defective | Total |

|---|---:|---:|---:|

| Training | 363 | 547 | 910 |

| Validation | 78 | 117 | 195 |

| Testing | 78 | 117 | 195 |

| Total | 519 | 781 | 1300 |



\### Data Preparation



\- SHA-256 hashing of decoded image pixels

\- Exact duplicate checking

\- Stratified 70/15/15 dataset splitting

\- Fixed random seed of 42

\- RGB image conversion

\- Image resizing to 128 x 128 pixels

\- ImageNet normalisation



\### Dataset Attribution



\- Dataset: Casting Product Image Data for Quality Inspection

\- Author: Ravirajsinh Dabhi

\- Source: \[Kaggle Dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)

\- Dataset Licence: \[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)



This project is an educational research prototype.



The original dataset, trained model checkpoints and modified

dataset images are not redistributed in this repository.



\## Machine Learning Methodology



\### Custom Convolutional Neural Network



The baseline model was developed using a custom CNN

architecture consisting of:



\- Three convolutional blocks

\- Batch normalisation

\- ReLU activation

\- Max pooling

\- Adaptive average pooling

\- Dropout regularisation

\- Fully connected classification layers

\- 89,538 trainable parameters



\### ResNet18 Transfer Learning



The improved model uses a pretrained ResNet18 architecture.



\- ImageNet-pretrained feature extractor

\- Frozen backbone

\- 512-dimensional feature vectors

\- Binary classification head

\- 1,026 trainable classifier parameters

\- Adam optimiser

\- Cross-entropy loss

\- Best checkpoint selected using validation macro F1



\## Explainable Artificial Intelligence



Grad-CAM generates heatmaps highlighting image regions

that influence the predicted classification.



The explainability module examines four prediction cases:



1\. True Positive

2\. True Negative

3\. False Positive

4\. False Negative



This helps investigate model behaviour and understand

potential prediction errors.



Grad-CAM visualisations indicate influential regions,

rather than verified defect boundaries.



\## Interactive Streamlit Dashboard



The visual inspection dashboard provides:



\- Single-image upload

\- Automated defect classification

\- Prediction confidence

\- Estimated defect probability

\- Original image visualisation

\- Grad-CAM heatmap

\- Heatmap overlay

\- Provisional low-confidence manual review warnings

\- Model evaluation statistics



The dashboard runs locally on CPU hardware.



\## FastAPI REST API



The trained model is exposed through a REST API,

allowing other applications to access its prediction

functionality.



\### Available Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | / | Service information |

| GET | /health | Model health check |

| POST | /predict | Image classification |



\### Example API Request



```bash

curl -X POST http://localhost:8000/predict \\

&#x20; -F "file=@sample.jpg"

```



\### Example API Response



The following response was observed during a local test:



```json

{

&#x20; "filename": "defective\_sample.jpg",

&#x20; "prediction": "Defective",

&#x20; "class\_id": 1,

&#x20; "confidence": 0.9985,

&#x20; "defect\_probability": 0.9985,

&#x20; "manual\_review\_recommended": false,

&#x20; "processing\_time\_ms": 495.85,

&#x20; "model": "ResNet18"

}

```



The API includes:



\- Image input validation

\- File-size restrictions

\- Invalid file rejection

\- JSON prediction responses

\- Request processing-time measurement

\- Manual review recommendations



The reported 495.85 ms processing time comes from one

local CPU request, not a comprehensive latency benchmark.



\## Automated Testing



All seven automated API tests passed successfully.



| Test | Result |

|---|---|

| Home Endpoint | Passed |

| Health Check | Passed |

| Valid Image Prediction | Passed |

| Invalid Image Rejection | Passed |

| Missing File Handling | Passed |

| Oversized File Rejection | Passed |

| Prediction Reproducibility | Passed |



These tests verify API functionality and input handling.

Predictive accuracy is evaluated separately using held-out

test images.



\## Repository Structure



```text

ai-visual-inspector/

|

|-- prepare\_data.py

|-- models.py

|-- train.py

|-- train\_resnet.py

|-- evaluate.py

|-- gradcam.py

|-- app.py

|-- api.py

|-- test\_api.py

|-- requirements.txt

|-- requirements-torch.txt

|-- README.md

|-- .gitignore

|

|-- results/

|   |-- cnn\_training.csv

|   |-- resnet\_training.csv

|   |-- test\_comparison.csv

|   |-- CNN\_predictions.csv

|   |-- ResNet18\_predictions.csv

|   |-- CNN\_confusion\_matrix.png

|   |-- ResNet18\_confusion\_matrix.png

|   |-- roc\_comparison.png

```



The dataset and trained checkpoints are generated or

obtained locally and excluded from version control.



\## Installation



\### Clone the Repository



```powershell

git clone https://github.com/adityaprasaddas369-lab/ai-visual-inspector.git



cd ai-visual-inspector

```



\### Create a Virtual Environment



```powershell

python -m venv .venv

```



\### Install Dependencies



```powershell

.\\.venv\\Scripts\\python.exe -m pip install -r requirements-torch.txt



.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



\## Reproducing the Experiments



Download the dataset from its authorised Kaggle source

and extract it into the following directory structure:



```text

data/

&#x20; casting\_512x512/

&#x20;   casting\_512x512/

&#x20;     def\_front/

&#x20;     ok\_front/

```



\### Prepare the Dataset



```powershell

.\\.venv\\Scripts\\python.exe prepare\_data.py

```



\### Train the Custom CNN



```powershell

.\\.venv\\Scripts\\python.exe train.py

```



\### Train ResNet18



```powershell

.\\.venv\\Scripts\\python.exe train\_resnet.py

```



\### Evaluate Both Models



```powershell

.\\.venv\\Scripts\\python.exe evaluate.py

```



\### Generate Grad-CAM Explanations



```powershell

.\\.venv\\Scripts\\python.exe gradcam.py

```



\### Launch the Interactive Dashboard



```powershell

.\\.venv\\Scripts\\python.exe -m streamlit run app.py

```



Dashboard URL:



http://localhost:8501



\### Launch the REST API



```powershell

.\\.venv\\Scripts\\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000

```



Interactive API Documentation:



http://localhost:8000/docs



\### Run Automated Tests



```powershell

.\\.venv\\Scripts\\python.exe -m pytest test\_api.py -v

```



\## Performance Visualisations



\### Custom CNN Confusion Matrix



!\[CNN Confusion Matrix](results/CNN\_confusion\_matrix.png)



\### ResNet18 Confusion Matrix



!\[ResNet18 Confusion Matrix](results/ResNet18\_confusion\_matrix.png)



\### ROC-AUC Comparison



!\[ROC Curve Comparison](results/roc\_comparison.png)



\## Real-World Applications



Potential applications include:



\- Manufacturing quality inspection

\- Industrial computer vision

\- Automated defect screening

\- Production-line monitoring

\- Human-assisted quality control

\- Manufacturing process optimisation



These are potential applications, not verified production

deployments.



\## Research Limitations



\- Evaluated on a single dataset.

\- Exact duplicate checking does not eliminate all potential

&#x20; near-duplicate or component-level data leakage.

\- Model confidence scores are not calibrated.

\- Grad-CAM does not guarantee precise defect localisation.

\- The 80% confidence warning threshold is provisional.

\- External industrial validation has not been performed.

\- Docker containerisation and cloud deployment remain planned.



This system is a research prototype and should not replace

certified industrial inspection procedures.



\## Future Improvements



\- Batch image inspection

\- Confidence calibration

\- Out-of-distribution detection

\- Advanced defect localisation

\- Additional model benchmarking

\- External dataset evaluation

\- Docker containerisation

\- Cloud deployment

\- Continuous integration and deployment

\- Production monitoring and model drift detection



\## Author



\*\*Aditya Prasad Das\*\*



MSc Artificial Intelligence



Interests: Artificial Intelligence, Machine Learning,

Deep Learning, Computer Vision and AI Engineering.



\### Connect With Me



\- \[GitHub](https://github.com/adityaprasaddas369-lab)

\- \[LinkedIn](https://www.linkedin.com/in/aditya-prasad-330845255/)

\- \[Portfolio](https://adityaprasaddas369-lab.github.io/)



\---

