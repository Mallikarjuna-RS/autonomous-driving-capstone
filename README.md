# Autonomous Driving AI

**Live app:** https://mallikarjuna-autonomous-driving.streamlit.app

Capstone project for the IIT Delhi AI/ML programme. It has two parts, shown as two tabs in one Streamlit app.

1. **Vehicle detection:** upload a road image and the model draws a box around each vehicle, cyclist or pedestrian.
2. **Tesla Autopilot safety:** an analysis of 294 fatal accidents involving Tesla cars (2013 to January 2023).

## Part 1: Vehicle detection

- **Data:** 5,626 road-camera images with 17,967 labelled boxes in 11 classes
- **Split:** 3,938 training, 844 validation and 844 test images, split by image
- **Model:** YOLO26n, pretrained on COCO and fine-tuned for 50 epochs (best epoch: 40)

| Measure | Test result |
|---|---|
| Precision | 0.692 |
| Recall | 0.624 |
| mAP50 | 0.654 |
| mAP50-95 | 0.486 |

The model is strong on cars (mAP50 0.92) and buses (0.91). It is weak on pedestrians (0.46), motorized vehicles (0.41) and non-motorized vehicles (0.18). It is a course project, not a safety system.

## Part 2: Tesla analysis

- 294 fatal accidents and 353 deaths, of which 19 deaths are verified as involving Autopilot
- A Tesla driver or occupant died in 47% of the accidents
- The car model is unknown in 62% of the accidents

**Limit:** the data has only fatal accidents and no miles driven, so it cannot show whether Autopilot is safer or more dangerous than a human driver.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `Autonomous_veich.ipynb` | Data preparation, training, evaluation and Tesla analysis |
| `app.py` | Streamlit dashboard |
| `models/best.pt` | Trained detector |
| `data/tesla_clean.csv` | Cleaned Tesla data, without victims' names |
| `outputs/` | Charts and test results |
| `sample_images/` | Demo images |

The raw images and labels are not included because of their size. The Plotly charts in the notebook do not display on GitHub; see them in the app.

The detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.
