# SAM 3 Benchmark Runbook (VI)

Tài liệu này tóm tắt cách chạy benchmark công khai của `facebookresearch/sam3` theo repo public hiện tại.

## 1. Repo public hiện hỗ trợ gì

Chạy trực tiếp từ repo:

- `SA-Co/Gold` image benchmark
- `SA-Co/Silver` image benchmark
- `SA-Co/VEval` video benchmark
- `ODinW13` và `Roboflow-VL100` eval configs

Lưu ý:

- Bảng 1 trong paper có thêm các benchmark external như `LVIS`, `COCO`, `COCO-O`, `ADE-847`, `PC-59`, `Cityscapes`.
- Ở trạng thái repo public hiện tại, không có sẵn bộ config/script public đầy đủ tương ứng cho toàn bộ nhóm external đó.
- Vì vậy, phần dễ tái lập nhất theo repo public là `SA-Co/Gold` và `SA-Co/Silver`.

## 2. Yêu cầu môi trường

Theo README của repo:

- Python `3.12+`
- PyTorch `2.7+`
- CUDA `12.6+`

Ví dụ cài đặt:

```bash
conda create -n sam3 python=3.12
conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"
```

Đăng nhập Hugging Face để repo tự tải checkpoint:

```bash
hf auth login
```

Bạn cũng cần xin quyền truy cập checkpoint tại:

- https://huggingface.co/facebook/sam3
- hoặc checkpoint mới hơn: https://huggingface.co/facebook/sam3.1

## 3. Sửa `eval_base.yaml`

File cần sửa:

- `sam3/train/configs/eval_base.yaml`

Các trường quan trọng:

- `paths.base_experiment_log_dir`
- `paths.base_annotation_path`
- `paths.base_annotation_path_silver`
- `paths.metaclip_img_path`
- `paths.sa1b_img_path`
- `paths.silver_img_path`
- `paths.bpe_path`

Ví dụ:

```yaml
paths:
  checkpoint_path: null
  base_experiment_log_dir: D:/Intern/ml/sam3_outputs
  base_annotation_path: D:/Datasets/SACo/Gold/annotations
  base_annotation_path_silver: D:/Datasets/SACo/Silver/annotations
  metaclip_img_path: D:/Datasets/SACo/Gold/metaclip_images
  sa1b_img_path: D:/Datasets/SACo/Gold/sa1b_images
  silver_img_path: D:/Datasets/SACo/Silver/images
  bpe_path: D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz
```

Gợi ý:

- Trên Windows, dùng dấu `/` trong YAML để đỡ lỗi escape path.

## 4. Tải dữ liệu

### SA-Co/Gold

Xem hướng dẫn chi tiết tại:

- `scripts/eval/gold/README.md`

Nguồn chính:

- Annotations: `SACo-Gold` trên Hugging Face hoặc Roboflow
- Images MetaCLIP: dùng cho 6/7 subset
- Images SA-1B: dùng cho subset `SA-1B captioner NPs`

### SA-Co/Silver

Xem hướng dẫn chi tiết tại:

- `scripts/eval/silver/README.md`

Nguồn chính:

- Annotations: `SACo-Silver` trên Hugging Face hoặc Roboflow
- 10 subset có cách chuẩn bị ảnh/frame khác nhau
- Dễ nhất là dùng bản processed đã host sẵn trên Roboflow

## 5. Chạy benchmark SA-Co/Gold

Ví dụ chạy local 1 GPU:

```bash
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_metaclip_nps.yaml --use-cluster 0 --num-gpus 1
```

Các config Gold:

```bash
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_metaclip_nps.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_sa1b_nps.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_attributes.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_crowded.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_wiki_common.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_fg_food.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_fg_sports.yaml --use-cluster 0 --num-gpus 1
```

Output mặc định sẽ nằm dưới:

```text
<base_experiment_log_dir>/gold_*/
```

## 6. Chạy benchmark SA-Co/Silver

Ví dụ BDD100k:

```bash
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_bdd100k.yaml --use-cluster 0 --num-gpus 1
```

Các config Silver:

```bash
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_bdd100k.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_droid.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_ego4d.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_fathomnet.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_food_rec.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_geode.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_inaturalist.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_nga.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_sav.yaml --use-cluster 0 --num-gpus 1
python sam3/train/train.py -c configs/silver_image_evals/sam3_silver_image_yt1b.yaml --use-cluster 0 --num-gpus 1
```

## 7. Chấm offline

### Gold, gộp cả 7 subset

Segmentation:

```bash
python scripts/eval/gold/eval_sam3.py --gt-folder D:/Datasets/SACo/Gold/annotations --pred-folder D:/Intern/ml/sam3_outputs --iou-type segm
```

Bounding box:

```bash
python scripts/eval/gold/eval_sam3.py --gt-folder D:/Datasets/SACo/Gold/annotations --pred-folder D:/Intern/ml/sam3_outputs --iou-type bbox
```

### Một subset bất kỳ

Segmentation:

```bash
python scripts/eval/standalone_cgf1.py --pred_file D:/Intern/ml/sam3_outputs/gold_metaclip_nps/dumps/gold_metaclip_nps/coco_predictions_segm.json --gt_files D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_a_release_test.json D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_b_release_test.json D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_c_release_test.json --iou_type segm
```

Bounding box:

```bash
python scripts/eval/standalone_cgf1.py --pred_file D:/Intern/ml/sam3_outputs/gold_metaclip_nps/dumps/gold_metaclip_nps/coco_predictions_bbox.json --gt_files D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_a_release_test.json D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_b_release_test.json D:/Datasets/SACo/Gold/annotations/gold_metaclip_merged_c_release_test.json --iou_type bbox
```

## 8. Mapping với Bảng 1

Trong repo public hiện tại, bạn có thể tái lập tốt nhất các phần sau:

- `SA-Co/Gold`: `cgF1`, `pmF1`, `IL_MCC`
- `SA-Co/Silver`: `cgF1`, `pmF1`, `IL_MCC`
- Box mode cho SA-Co: dùng `--iou-type bbox`
- Segmentation mode cho SA-Co: dùng `--iou-type segm`

Các benchmark external trong Bảng 1:

- `LVIS`
- `COCO`
- `COCO-O`
- `ADE-847`
- `PC-59`
- `Cityscapes`

Hiện chưa có bộ lệnh public một-một rõ ràng tương ứng trong repo này.

## 9. Lưu ý phần cứng

SAM 3 khá nặng. Với GPU VRAM thấp, benchmark full-size có thể bị `CUDA out of memory`.

Nếu gặp OOM:

- giảm `scratch.num_val_workers`
- bật `scratch.gather_pred_via_filesys: true`
- chạy từng subset riêng
- cân nhắc GPU lớn hơn

Nếu bạn chấp nhận không bám đúng số trong paper, có thể giảm:

- `scratch.resolution`

Nhưng khi đó kết quả sẽ không còn so sánh công bằng với Bảng 1.
