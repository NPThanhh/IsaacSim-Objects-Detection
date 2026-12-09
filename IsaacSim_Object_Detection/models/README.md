# 🧠 models — RT-DETR Object Detection Weights

PyTorch checkpoint weights (`.pt`) used by `rt_detr_node.py`:

* **`best.pt`** *(default)*: Fine-tuned RT-DETR weights trained specifically on conveyor cube classes (`white`, `green`, `red`) in Isaac Sim.
* **`rtdetr-l.pt`**: Official pretrained Ultralytics `RT-DETR-Large` checkpoint kept as a baseline / fine-tuning starting point.

To override the model at runtime, pass `--model /path/to/weights.pt` to `rt_detr_node.py`.
