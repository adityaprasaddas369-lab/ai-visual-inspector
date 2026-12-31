\# AI Visual Inspector



An end-to-end industrial computer vision system for

automated manufacturing defect detection using PyTorch,

transfer learning, explainable AI, Streamlit and FastAPI.



\## Project Overview



AI Visual Inspector classifies metal casting components

as acceptable or defective. The system combines deep

learning, model benchmarking, explainable predictions

and an interactive inspection interface.



\## Key Results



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



ResNet18 achieved a 10.77 percentage-point improvement

in test accuracy and reduced missed defects by 82.14%

compared with the custom CNN baseline.



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Casting Image Dataset] --> B\[Data Preparation]

&#x20;   B --> C\[SHA-256 Duplicate Checking]

&#x20;   C --> D\[Stratified Train Validation Test Split]

&#x20;   D --> E\[Custom CNN]

&#x20;   D --> F\[Pretrained ResNet18]

&#x20;   E --> G\[Independent Evaluation]

&#x20;   F --> G

&#x20;   F --> H\[Saved ResNet18 Checkpoint]

&#x20;   H --> I\[Streamlit Dashboard]

&#x20;   H --> J\[FastAPI REST API]

&#x20;   I --> K\[Grad-CAM Explainability]

&#x20;   J --> L\[Automated API Testing]

```



\## Dataset



The project uses 1,300 unique casting component images.



| Dataset Split | Acceptable | Defective | Total |

|---|---:|---:|---:|

| Training | 363 | 547 | 910 |

| Validation | 78 | 117 | 195 |

| Test | 78 | 117 | 195 |

| Total | 519 | 781 | 1300 |



Data preparation includes:



\- SHA-256 hashing of decoded image pixels

\- Exact duplicate checking

\- Stratified 70/15/15 dataset splitting

\- Fixed random seed of 42

\- Image resizing to 128 x 128 pixels

\- ImageNet normalisation



Dataset source and redistribution licence:

to be confirmed before public redistribution.



\## Machine Learning Approach



\### Custom CNN



\- Three convolutional blocks

\- Batch normalisation

\- Max pooling

\- Adaptive average pooling

\- Dropout regularisation

\- 89,538 trainable parameters



\### Transfer Learning



\- Pretrained ResNet18 backbone

\- Frozen feature extractor

\- 512-dimensional feature vectors

\- Trainable binary classification head

\- 1,026 trainable classifier parameters

\- Adam optimisation

\- Best checkpoint selected using validation macro F1



\## Explainable AI



Grad-CAM visualises image regions influencing the

predicted class.



The system generates explanations for:



\- True positives

\- True negatives

\- False positives

\- False negatives



\## Interactive Dashboard



The Streamlit application supports:



\- Single-image inspection

\- Binary defect classification

\- Model confidence scores

\- Grad-CAM heatmaps

\- Provisional low-confidence review warnings



\## REST API



| Method | Endpoint | Description |

|---|---|---|

| GET | / | Service information |

| GET | /health | Health check |

| POST | /predict | Image classification |



Example request:



```bash

curl -X POST http://localhost:8000/predict \\

&#x20; -F "file=@sample.jpg"

```



The API also reports request processing time.



One local CPU demonstration completed in 495.85 ms.

This is an individual measurement, not a latency benchmark.



\## Automated Testing



All seven API tests passed locally:



\- Service endpoint

\- Health check

\- Valid image processing

\- Invalid image rejection

\- Missing file handling

\- Oversized file rejection

\- Prediction reproducibility



\## Technology Stack



\- Python 3.12

\- PyTorch

\- TorchVision

\- ResNet18

\- Scikit-learn

\- NumPy

\- Pandas

\- Matplotlib

\- Streamlit

\- FastAPI

\- Pytest



\## Installation



Clone the repository and create a virtual environment.



```powershell

python -m venv .venv



.\\.venv\\Scripts\\python.exe -m pip install -r requirements-torch.txt



.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



\## Reproducing the Experiments



Obtain the original dataset from its authorised source

and extract it into the following structure:



```text

data/

&#x20; casting\_512x512/

&#x20;   casting\_512x512/

&#x20;     def\_front/

&#x20;     ok\_front/

```



Prepare the dataset:



```powershell

.\\.venv\\Scripts\\python.exe prepare\_data.py

```



Train the models:



```powershell

.\\.venv\\Scripts\\python.exe train.py

.\\.venv\\Scripts\\python.exe train\_resnet.py

```



Evaluate the models and generate explanations:



```powershell

.\\.venv\\Scripts\\python.exe evaluate.py

.\\.venv\\Scripts\\python.exe gradcam.py

```



Launch the dashboard:



```powershell

.\\.venv\\Scripts\\python.exe -m streamlit run app.py

```



Launch the API:



```powershell

.\\.venv\\Scripts\\python.exe -m uvicorn api:app --port 8000

```



Run the automated tests:



```powershell

.\\.venv\\Scripts\\python.exe -m pytest test\_api.py -v

```



\## Evaluation Visualisations



!\[CNN Confusion Matrix](results/CNN\_confusion\_matrix.png)



!\[ResNet18 Confusion Matrix](results/ResNet18\_confusion\_matrix.png)



!\[ROC Curve Comparison](results/roc\_comparison.png)



\## Research Limitations



\- Evaluated on a single dataset.

\- Exact duplicate checking does not eliminate all

&#x20; possible near-duplicate or component-level leakage.

\- Model probabilities are not calibrated.

\- Grad-CAM indicates influential regions rather than

&#x20; verified defect boundaries.

\- No external industrial validation has been performed.

\- Docker deployment remains planned.



This application is a research prototype and not a

certified industrial quality-control system.



\## Future Improvements



\- Batch image inspection

\- Confidence calibration

\- Out-of-distribution detection

\- External dataset evaluation

\- Docker deployment

\- Cloud hosting and monitoring



\## Author



Aditya Prasad Das



MSc Artificial Intelligence

University of Bristol, United Kingdom



GitHub:

https://github.com/adityaprasaddas369-lab



LinkedIn:

https://www.linkedin.com/in/aditya-prasad-330845255/



Portfolio:

https://adityaprasaddas369-lab.github.io/

