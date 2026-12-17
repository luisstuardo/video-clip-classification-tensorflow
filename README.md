# Video Clip Classification with MobileNetV2 and LSTM

Can features extracted from sampled frames distinguish clips labeled `Violence` and `NonViolence`? This computer vision case study documents frame sampling, an attempted TensorFlow/Keras training pipeline, and saved Colab predictions from a checkpoint loaded from Google Drive.

[Open the notebook and its saved outputs](Deteccion_violencia.ipynb)

## Data and method

- **Unit of analysis.** One labeled video clip from the *Real Life Violence Situations Dataset*. The saved arrays show 1,800 training clips and 200 evaluation clips after a random 90/10 split. [Source dataset on Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)
- **Frame sampling.** Use OpenCV to sample 16 frames across each clip and resize them to 64 × 64 pixels. The training data builder skips clips for which it extracts fewer than 16 frames.
- **Training experiment.** Freeze an ImageNet-pretrained MobileNetV2 as a feature extractor. The recorded training attempt flattens the clip dimension into individual frames and stops when reshaping the feature maps for the LSTM.
- **Saved inference.** Extract a 1,280-value feature vector per frame with MobileNetV2. The demo averages across frames for the loaded checkpoint's expected input shape of `(batch, 1, 1280)`. Averaging discards frame order, so this demo does not establish that the classifier uses temporal information.

## Saved evidence

| Clip | Dataset label | Saved prediction | Model score |
| --- | --- | --- | ---: |
| `NV_1000.mp4` | `NonViolence` | `Violence` | 90.36% |
| `V_103.mp4` | `Violence` | `Violence` | 93.54% |

In the saved demo, `NV_1000.mp4` is a false positive against the dataset label. The percentages are scores for individual clips. Estimating the false-positive rate would require evaluating a held-out set of labeled clips.

![Grid of 16 frames sampled from one clip](1.png)

[Colab capture for V_103.mp4](3.png)

## Open or reproduce

- **Review the saved experiment.** Read [Deteccion_violencia.ipynb](Deteccion_violencia.ipynb) and the screenshots directly on GitHub. The notebook shows the saved frame samples, data shapes, and predictions. The training and input shape diagnostics are summarized in Markdown.
- **Repeat checkpoint inference.** Use Google Colab with OpenCV, TensorFlow/Keras, NumPy, and Matplotlib. Download the source dataset from Kaggle and mount Drive with the original `model_MobilenetLSTM.h5` file. Update the checkpoint and clip paths in the **Checkpoint inference** section. Verify the checkpoint's input shape and training-time class order before interpreting predictions.
- **Rebuild the training experiment.** The historical cells reference `features.npy`, `labels.npy`, and `video_files_paths.npy` on Drive. For a fresh run, keep one label per clip, extract an ordered sequence with shape `(clips, 16, 1280)`, and apply the same sampling, color conversion, and normalization in training and inference. Evaluate on held-out clips and report a confusion matrix and per-class precision and recall.

The source dataset and the Drive artifacts are external dependencies. Confirm the dataset's terms and permission to redistribute its footage and derived screenshots before making the repository public.
