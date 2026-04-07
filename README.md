# YOLO Image Manipulation

A Python project that uses YOLOv8 segmentation to perform 4 image manipulation tasks.

## Project Structure

```
yolo_image_manipulation/
├── main.py                        # Main script with all 4 functions
├── models/
│   └── yolov8n-seg.pt             # YOLO segmentation model
├── inputs/
│   ├── test_image.jpg             # Input image to process
│   ├── replacement_object.png     # Object used for replacement
│   └── new_background.jpg         # New background image
├── outputs/
│   ├── object_removed.jpg         # Result of Function 1
│   ├── object_replaced.jpg        # Result of Function 2
│   ├── bg_removed.png             # Result of Function 3
│   └── bg_replaced.jpg            # Result of Function 4
└── README.md
```

## Installation

```bash
pip install ultralytics opencv-python matplotlib ipywidgets
```




```bash
python main.py
```


## Model Download

```python
from ultralytics import YOLO
model = YOLO("yolov8n-seg.pt")  # Auto-downloads on first run
```
