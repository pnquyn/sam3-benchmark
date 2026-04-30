# Runbook cho Table 2 và Table 3 của SAM 3 trên ODinW13

Tài liệu này ưu tiên hướng chạy **thực dụng, phù hợp cho sinh viên** và được **giới hạn hoàn toàn trên ODinW13**: chạy được, có kết quả để báo cáo, và bám tương đối sát repo public hiện tại.

## 1. Bảng nào là gì

Theo paper `SAM 3: Segment Anything with Concepts`:

- **Table 2**: zero-shot và 10-shot transfer trên:
  - `ODinW13`
  - `RF-100VL` / `Roboflow-100VL`
- **Table 3**: 1-exemplar prompting trên:
  - `COCO`
  - `LVIS`
  - `ODinW13`
  - 3 chế độ:
    - `T`: text-only
    - `I`: image-only
    - `T+I`: text + image

Trong runbook này, mình **chỉ tái lập phần ODinW13**:

- **Table 2**: `ODinW13` zero-shot và 10-shot
- **Table 3**: `ODinW13` với `T / I / T+I`

Các phần sau được xem là **ngoài phạm vi** của tài liệu này:

- `RF-100VL`
- `COCO`
- `LVIS`

## 2. Điều quan trọng trước khi chạy

Repo public hiện tại hỗ trợ rất tốt cho phần mình cần:

- `ODinW13` eval
- `ODinW13` few-shot training

Vì vậy, nếu mục tiêu là làm bài/đồ án ổn:

1. **Chạy Table 3 trên ODinW13**
2. **Chạy Table 2 zero-shot trên ODinW13**
3. **Chạy Table 2 10-shot trên ODinW13**

## 3. Môi trường

Theo README của repo:

```bash
conda create -n sam3 python=3.12
conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"
hf auth login
```

Checkpoint:

- xin quyền tại `https://huggingface.co/facebook/sam3`
- hoặc `https://huggingface.co/facebook/sam3.1`

## 4. Dataset cần tải

### ODinW13

Theo `README_TRAIN.md`, làm theo hướng dẫn tải dữ liệu từ GLIP:

- `https://github.com/microsoft/GLIP`

Sau khi tải, cấu trúc thư mục nên giống:

```text
<ODINW_ROOT>/
  AerialMaritimeDrone/
  Aquarium/
  CottontailRabbits/
  EgoHands/
  ...
```

## 5. Dung lượng đĩa cần bao nhiêu

Vì tài liệu này chỉ chạy **ODinW13**, dung lượng thực tế nhẹ hơn nhiều so với lúc tính thêm RF100-VL.

Mình đã đo trực tiếp 13 file zip ODinW13 mà script tải:

- tổng file nén: **2.09 GB**

Từ đó, ước lượng hợp lý cho server là:

- **ODinW13 sau giải nén**: khoảng **4-6 GB**
- **venv + PyTorch + dependency train/dev**: khoảng **10-15 GB**
- **SAM 3 checkpoint/Hugging Face cache**: khoảng **5-8 GB**
- **outputs/logs/dumps cho các run ODinW13**: khoảng **5-10 GB**

=> Tổng dùng thực tế:

- **tối thiểu dùng được**: khoảng **30 GB**
- **khuyên dùng**: **40 GB**
- **thoải mái để rerun vài lần**: **50 GB**

Nếu chỉ làm một phần nhỏ hơn, ví dụ:

- chỉ `Table 3`
- hoặc chỉ `Table 2 zero-shot`

thì thậm chí **25-30 GB** cũng có thể đủ.

## 6. Các file config bạn sẽ dùng

### Table 2

- Zero-shot ODinW13:
  - `sam3/train/configs/odinw13/odinw_text_only.yaml`
- 10-shot ODinW13:
  - `sam3/train/configs/odinw13/odinw_text_only_train.yaml`

### Table 3

- `T`:
  - `sam3/train/configs/odinw13/odinw_text_only_positive.yaml`
- `I`:
  - `sam3/train/configs/odinw13/odinw_visual_only.yaml`
- `T+I`:
  - `sam3/train/configs/odinw13/odinw_text_and_visual.yaml`

Ghi chú:

- 3 config trên dùng `positive_split: true`, nên phù hợp với kiểu đánh giá `AP+` của Table 3.

## 7. Cách chạy gọn nhất mình khuyên

Nếu bạn không có nhiều thời gian, hãy làm theo thứ tự này:

1. Chạy **Table 3 trên ODinW13** trước
2. Chạy **Table 2 zero-shot trên ODinW13**
3. Chạy **Table 2 10-shot trên ODinW13**

Lý do:

- ODinW13 có config công khai rõ nhất
- Có sẵn script gộp kết quả
- Dễ viết báo cáo "partial reproduction"

## 8. Lệnh mẫu cho Table 3 trên ODinW13

Ví dụ đặt:

- `ODINW_ROOT=D:/Datasets/ODinW13`
- `OUT_DIR=D:/Intern/ml/sam3_outputs/table3_odinw`
- `BPE=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz`

### 7.1 Text-only (T)

Chạy từng dataset bằng `submitit.job_array.task_index` từ `0` đến `12`:

```bash
python sam3/train/train.py -c configs/odinw13/odinw_text_only_positive.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table3_odinw/text_only paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0
```

Sau đó lặp lại với `task_index=1,2,...,12`.

### 7.2 Visual-only (I)

```bash
python sam3/train/train.py -c configs/odinw13/odinw_visual_only.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table3_odinw/visual_only paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0
```

Lặp lại cho `0..12`.

### 7.3 Text + Visual (T+I)

```bash
python sam3/train/train.py -c configs/odinw13/odinw_text_and_visual.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table3_odinw/text_and_visual paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0
```

Lặp lại cho `0..12`.

### 7.4 Gộp kết quả ODinW13

Script gộp:

```bash
python scripts/extract_odinw_results.py --res_dir D:/Intern/ml/sam3_outputs/table3_odinw/text_only/logs
python scripts/extract_odinw_results.py --res_dir D:/Intern/ml/sam3_outputs/table3_odinw/visual_only/logs
python scripts/extract_odinw_results.py --res_dir D:/Intern/ml/sam3_outputs/table3_odinw/text_and_visual/logs
```

## 9. Lệnh mẫu cho Table 2 trên ODinW13

### 8.1 Zero-shot

```bash
python sam3/train/train.py -c configs/odinw13/odinw_text_only.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table2_odinw/zeroshot paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0
```

Lặp lại cho `0..12`, rồi gộp:

```bash
python scripts/extract_odinw_results.py --res_dir D:/Intern/ml/sam3_outputs/table2_odinw/zeroshot/logs
```

### 8.2 10-shot

Config train đã ghi sẵn:

- `odinw_train.train_file: fewshot_train_shot10_seed300`

Chạy:

```bash
python sam3/train/train.py -c configs/odinw13/odinw_text_only_train.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table2_odinw/shot10_seed300 paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0
```

Lặp lại cho `0..12`, rồi gộp:

```bash
python scripts/extract_odinw_results.py --res_dir D:/Intern/ml/sam3_outputs/table2_odinw/shot10_seed300/logs
```

Muốn gần paper hơn, chạy thêm 2 seed còn lại:

- `fewshot_train_shot10_seed30`
- `fewshot_train_shot10_seed3`

Override trực tiếp trên command line:

```bash
python sam3/train/train.py -c configs/odinw13/odinw_text_only_train.yaml --use-cluster 0 --num-gpus 1 paths.odinw_data_root=D:/Datasets/ODinW13 paths.experiment_log_dir=D:/Intern/ml/sam3_outputs/table2_odinw/shot10_seed30 paths.bpe_path=D:/Intern/ml/sam3/assets/bpe_simple_vocab_16e6.txt.gz submitit.job_array.task_index=0 odinw_train.train_file=fewshot_train_shot10_seed30
```

Với đồ án sinh viên, **1 seed (`300`) là đủ hợp lý** nếu compute hạn chế. Chỉ cần ghi rõ trong báo cáo.

## 10. Mức tái lập mình khuyên ghi trong báo cáo

Bạn có thể viết rất an toàn như sau:

- “Chúng tôi thực hiện **partial reproduction** của Table 2 và Table 3 trên các thành phần mà repo public hỗ trợ rõ ràng nhất.”
- “Cụ thể, chúng tôi tái lập:
  - zero-shot và 10-shot trên ODinW13 cho Table 2
  - T / I / T+I trên ODinW13 cho Table 3”
- “Các thành phần ngoài ODinW13 không được tái lập trong đợt chạy này để giữ phạm vi phù hợp với tài nguyên tính toán.”

## 11. Nếu máy yếu, nên giảm gì

Nếu gặp `CUDA out of memory`:

- đổi `--num-gpus 1`
- giảm batch bằng cách sửa config:
  - `scratch.val_batch_size: 1`
  - `scratch.train_batch_size: 1`
- giảm worker:
  - `scratch.num_val_workers: 0`
  - `scratch.num_train_workers: 0`
- nếu vẫn nặng, giảm:
  - `scratch.resolution: 896`
  - hoặc `840`

Nhưng nhớ ghi trong báo cáo:

- “resolution đã được giảm so với mặc định để phù hợp tài nguyên máy”

## 12. Kế hoạch ngắn gọn nhất

Nếu chỉ có 1-2 ngày:

1. setup môi trường
2. tải `ODinW13`
3. chạy Table 3 trên `ODinW13`:
   - `T`
   - `I`
   - `T+I`
4. chạy Table 2 trên `ODinW13`:
   - zero-shot
   - 10-shot seed300
5. gộp số và đưa vào báo cáo

Đây là lộ trình có xác suất thành công cao nhất.
