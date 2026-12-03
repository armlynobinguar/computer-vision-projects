# Computer Vision

A collection of Google Colab and Jupyter notebooks on object detection, instance segmentation, image classification and dataset preparation for computer vision models.

![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

## About

These notebooks were gathered as working references while learning practical computer vision pipelines: getting annotated data into the right format (COCO JSON, TFRecord), fine-tuning pre-trained detectors and segmentation models, and training a small classifier. Two of the notebooks work with school / non-school imagery (the paths reference a "GigaChallenge" dataset folder); the others follow public tutorials (Detectron2 on a custom COCO dataset, and a stomata detection microscope workflow).

## Repository at a glance

| | |
|---|---|
| Created | December 31, 2021 |
| Last commit | December 31, 2021 |
| Commits | 5 |
| Main language | Jupyter Notebook |
| License | MIT |
| Status | Archived learning project, no longer maintained |

## What's inside

| File | What it does |
|---|---|
| `Detectron2_custom_coco_data_segmentation.ipynb` | Installs Detectron2, registers the small "fruits_nuts" COCO-format dataset (3 classes of fruits and nuts), fine-tunes a COCO-pretrained Mask R-CNN R50-FPN model, visualizes predictions and benchmarks inference speed. Based on the DLology tutorial "How to train Detectron2 with Custom COCO Datasets". |
| `StomataDetectorModelTraining.ipynb` | End-to-end guide for a stomata detection microscope system: annotating images with Labelbox, converting Labelbox JSON to COCO JSON, train/val split with `cocosplit`, COCO to TFRecord conversion with Albumentations padding, training an SSD MobileNet V2 FPNLite 640x640 model with the TensorFlow Object Detection API, exporting a SavedModel for a Jetson Nano, and running inference on test images. |
| `cnn_binary_classifier_with_hog.ipynb` | Keras CNN binary classifier (school vs. non_school) trained on 256x256 grayscale HOG feature images. Includes train/val/test splitting, data augmentation with `ImageDataGenerator`, precision/recall/AUC tracking and a prediction helper that computes HOG features with scikit-image. |
| `tfrecords.ipynb` | Converts a bounding-box and segmentation export into COCO-style JSON with pandas, then writes TFRecord files following the TensorFlow `create_coco_tf_record` approach and the Keras TFRecord recipe, and reads a sample record back. |
| `LICENSE` | MIT License. |

## Topics covered

- Instance segmentation with Detectron2 (Mask R-CNN, model zoo configs, `DefaultTrainer`, `DefaultPredictor`)
- Object detection with the TensorFlow 2 Object Detection API (SSD MobileNet V2 FPNLite), checkpoint export to SavedModel
- Annotation formats: Labelbox JSON, COCO JSON (`pycocotools`), TFRecord and label map `.pbtxt` files
- Data augmentation for bounding boxes with Albumentations
- Histogram of Oriented Gradients (HOG) features with scikit-image as input to a CNN
- Binary image classification in Keras with precision, recall and AUC metrics

## Getting started

The notebooks were written for Google Colab with a GPU runtime and install most of their dependencies in their first cells (Detectron2, the TensorFlow models repository, Albumentations, `pycocotools`). Open a notebook in Colab, switch the runtime to GPU and run the cells in order.

Note that several notebooks expect data that is not included in this repository: the HOG classifier reads an archive from the author's Google Drive, `tfrecords.ipynb` reads a local `data/` folder and imports a local `tfrecords` module, and the stomata notebook asks you to download a dataset ZIP from the Google Drive link given in the notebook. The Detectron2 notebook downloads its sample dataset itself.

## Commit history

- **December 31, 2021**: repository created and the four notebooks uploaded in a single day (5 commits).

## Author

Armielyn Obinguar ([@armlynobinguar](https://github.com/armlynobinguar))
