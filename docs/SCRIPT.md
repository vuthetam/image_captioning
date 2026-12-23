# Thứ tự chạy script

Chạy các lệnh từ thư mục gốc của project. Cần có dataset MS COCO và cấu hình đường dẫn trong `.env` hoặc dùng giá trị mặc định trong `src/shared/config.py`.

Tên script sinh caption thống nhất là `generate_captions.py` trong thư mục của từng pipeline:

| Phiên bản | Script |
| --- | --- |
| Baseline | `script/baseline/generate_captions.py` |
| Image RAG | `script/image_rag/generate_captions.py` |
| Text RAG | `script/text_rag/generate_captions.py` |
| Multimodal RAG | `script/multimodal_rag/generate_captions.py` |
| Semantic Cue Fusion | `script/semantic_cue_fusion/generate_captions.py` |

Mã nguồn và script V1–V4 đã được loại bỏ. Baseline được tách riêng trong
`src/baseline` và `script/baseline`. Baseline, image RAG, text RAG và multimodal RAG vẫn dùng
`src/shared` và vocabulary `artifacts/vocab_v3.json`; giữ nguyên vocabulary hiện có
để tương thích với checkpoint.

V5 được đổi tên thành `image_rag`, V6 thành `text_rag`, V7 thành `multimodal_rag`
trong cả `src` và `script`. Thư mục artifacts/checkpoint và `RUN_MODE` hiện có được
giữ nguyên. Khi tiếp tục một lần chạy cũ, dùng đúng `RUN_MODE` cũ; tên mới trong
các ví dụ bên dưới dành cho lần chạy mới.

## 1. Chuẩn bị dữ liệu

```bash
python script/shared/preprocess_mscoco.py
```

Script đọc `dataset_coco.json`, tách dữ liệu thành train/validation/test và tạo:

- `artifacts/splits/train_df.parquet`
- `artifacts/splits/val_caption_df.parquet`
- `artifacts/splits/test_df.parquet`

Cả ba split giữ `imgid` nội bộ và bổ sung `cocoid` (COCO image ID) từ JSON gốc.
Test vẫn có một dòng cho mỗi ảnh, kèm toàn bộ caption tham chiếu.

### Flickr30k: chỉ tạo tập test Karpathy

```bash
python script/shared/preprocess_flickr30k_test.py --dataset-path D:/workspace/ML/dataset/flickr30k/dataset_flickr30k.json
```

Script lấy các ảnh có `split == "test"` và ghi mặc định
`artifacts/splits/flickr30k_test_df.parquet`. Có thể đổi đích bằng `--output-path PATH`;
không cần thêm biến config. Script không sao chép ảnh.

Mỗi dòng chứa `imgid`, `filepath`, `filename`, `split`, `all_tokens`, `all_raws`.
Giữ nguyên IDs, thứ tự ảnh, captions và tokens từ JSON; không thêm `cocoid`.
`filepath` mặc định là chuỗi rỗng vì ảnh Flickr30k có thể nằm trong một thư mục chung.
File Karpathy Flickr30k có 1.000 ảnh test và 5.000 captions tham chiếu.
Khi đánh giá, đặt `INFERENCE_DF_PATH` trỏ tới file này rồi chạy `evaluate.py --skip-chair`.

Để copy riêng các ảnh test từ thư mục ảnh Flickr30k đầy đủ:

```bash
python script/shared/copy_test_images.py --test-df artifacts/splits/flickr30k_test_df.parquet --images-dir D:/workspace/ML/dataset/flickr30k/images --output-dir D:/workspace/ML/dataset/flickr30k/test_images
```

Script giữ nguyên nội dung ảnh, copy trực tiếp các file vào thư mục `--output-dir`,
không tạo thêm thư mục con theo split. Kiểm tra các ảnh nguồn trước khi copy và báo lỗi nếu thiếu.
`--output-dir` bắt buộc; `--test-df` và `--images-dir` mặc định lấy `TEST_DF_PATH`, `IMAGES_DIR`
để dùng được cả MSCOCO. `filepath` rỗng hoặc không có cột này thì tìm ảnh trực tiếp trong thư mục nguồn.

## 2. Tạo vocabulary

```bash
python script/shared/build_vocab.py
```

Script đọc `train_df.parquet`, tạo vocabulary từ cột `tokens` với ngưỡng tần suất mặc định là `5`, rồi ghi:

```text
artifacts/vocab_v3.json
```

## 3. Xây dựng Knowledge Base cho RAG

Retrieval dùng **OpenCLIP** cho cả image embeddings và text embeddings. Cài thêm:

```bash
pip install -r requirements-retrieval.txt
```

Chọn một checkpoint trong `.env` bằng `RETRIEVAL_OPENCLIP_MODEL_ID`:

| Checkpoint | Model ID |
| --- | --- |
| OpenAI ViT-B/32 gốc, 224 | `hf-hub:timm/vit_base_patch32_clip_224.openai` |
| OpenAI ViT-L/14 gốc, 224 (mặc định) | `hf-hub:timm/vit_large_patch14_clip_224.openai` |
| Apple DFN2B ViT-L/14, 224 | `hf-hub:apple/DFN2B-CLIP-ViT-L-14` |
| Apple DFN5B ViT-H/14, 224 | `hf-hub:apple/DFN5B-CLIP-ViT-H-14` |

ID được truyền trực tiếp cho OpenCLIP, gồm cả prefix `hf-hub:`.
Image transform và text tokenizer được lấy cùng checkpoint.
`VISUAL_ENCODER_MODEL` vẫn dùng Transformers để lấy patch/CLS features cho captioning.

Khi đổi checkpoint, hoặc chuyển từ retrieval bằng Transformers sang OpenCLIP,
cần tạo lại image embeddings, text FAISS index và các kết quả retrieval. Nếu dùng
I2I, cũng tạo lại image FAISS index. Cả ảnh và text phải dùng cùng checkpoint.
Giảm `RETRIEVAL_IMAGE_BATCH_SIZE` trong `.env` nếu thiếu VRAM khi dùng H/14
(mặc định 64; có thể bắt đầu với 16).

Chuẩn bị thêm các dependency cho bước xây KB:

```bash
pip install -r requirements-kb.txt
```

Hai bước chạy độc lập, theo thứ tự:

```bash
python script/shared/build_kb_i2t_metadata.py
python script/shared/build_kb_i2t_index.py
```

`build_kb_i2t_metadata.py` chỉ dùng caption của tập **train**. FACTUAL Base bản `-id`
(`lizhuang144/flan-t5-base-VG-factual-sg-id`, hằng số trong `build_kb_i2t_metadata.py`)
chạy inference với `return_text=False`, giữ định danh entity và marker `v:`/`pv:`.
pySimpleNLG chạy thuần Python, không cần Java, chỉ hiện thực dạng phân từ của
động từ; danh từ được ghép trực tiếp để giữ nguyên dạng FACTUAL trả về.
FACTUAL và OpenCLIP được tải trong hai lần chạy riêng biệt.

Metadata giữ `imgid`, `filepath`,
`filename`, `caption` và `tokens` gốc, rồi bổ sung:

- `objects`: danh sách tên object, không có hậu tố ID.
- `attributes`: các struct `{object, attribute}`, bỏ qua số lượng trong graph.
- `triplets`: các struct `{subject, predicate, object, voice}`.
- `object_texts`, `attribute_texts`, `triplet_texts`: cụm linearized tương ứng.

Ví dụ graph `(man, v:ride, bicycle), (bicycle, is, red)` tạo các cụm
`man`, `bicycle`, `red bicycle`, `man riding bicycle`.
Quan hệ `pv:park on` được dựng thành `parked on`, không đổi vai subject/object.
Không tự thêm mạo từ, suy ra thì hay đổi số ít/số nhiều của danh từ.
Không lưu trường số lượng của graph vào metadata hay ghép vào keyword. Từ điển SimpleNLG
giúp chọn thuộc tính tính từ đứng trước danh từ; trạng thái như `made of wood`
đứng sau danh từ, không tự thêm động từ `be`.
Đây là linearization theo luật/lexicon, không đảm bảo ngữ pháp hay parsing chính
xác tuyệt đối. Cần kiểm tra mẫu thật trước khi dùng các cụm cho thí nghiệm truy hồi.

Cấu hình trong `src/shared/config.py`: đường dẫn train/KB,
`RETRIEVAL_OPENCLIP_MODEL_ID` và `SCENE_GRAPH_BATCH_SIZE` cho FACTUAL.
OpenCLIP dùng `KB_I2T_INDEX_BATCH_SIZE` trong config (mặc định `32` caption/batch/GPU),
đọc từ `I2T_INDEX_BATCH_SIZE` trong `.env` (ví dụ `I2T_INDEX_BATCH_SIZE=64`).
Hai script tự chọn CUDA nếu có và hỗ trợ chia dữ liệu bằng Accelerate.
Để tạo index trên hai GPU:

```bash
accelerate launch --multi_gpu --num_processes 2 script/shared/build_kb_i2t_index.py
```

Mỗi process encode một đoạn dòng liên tiếp của metadata trên GPU riêng và ghi
FAISS shard tạm. Process chính ghép các shard theo thứ tự rank, kiểm tra số vector
của từng shard và tổng số vector, rồi đổi tên index sang tên cuối. Metadata giữ nguyên.
Máy chạy cần dùng chung đường dẫn metadata/output cho mọi process.
Giao thức trích xuất cố định trong `PARSING_OPTIONS` ở `build_kb_i2t_metadata.py`:
2 beams, giới hạn input/output 128/256 token. Các giá trị này độc lập với
tham số sinh caption của mô hình chính.

Đầu vào quá dài, đầu ra chạm giới hạn, hoặc graph sai định dạng sẽ dừng để kiểm tra,
không âm thầm cắt hoặc bỏ đơn vị. Graph chỉ có entity riêng lẻ vẫn được giữ.

Metadata được ghi theo batch vào Parquet tạm (mỗi rank một shard khi dùng nhiều GPU),
sau đó ghép các shard và đổi tên thành `kb_i2t_metadata.parquet` khi hoàn tất bước metadata.
Nếu bị ngắt trong lúc tạo metadata, lần chạy metadata sau xử lý lại từ đầu.
`kb_i2t_manifest.json` nằm cùng thư mục với metadata, giữ model commit đã chọn
để các lần chạy dùng cùng phiên bản. File chỉ lưu hai trường `model` và `revision`.
Trên Kaggle cần Internet khi tải checkpoint/package lần đầu.

`build_kb_i2t_index.py` đọc `kb_i2t_metadata.parquet`, tạo text embedding **của caption gốc**
bằng `RETRIEVAL_OPENCLIP_MODEL_ID`, chuẩn hóa vector và thêm vào FAISS theo đúng thứ tự
dòng metadata. Script chỉ ghi index và không sửa metadata. Hai bước tạo các file:

- `artifacts/<retrieval-model-id>/kb/kb_i2t_index.faiss`
- `artifacts/<retrieval-model-id>/kb/kb_i2t_metadata.parquet`

Index vẫn theo caption để tương thích với text RAG hiện tại. Các cụm được lưu
để kiểm tra và phục vụ bước xây index theo đơn vị sau này; model train vẫn đọc
tokens caption. Mỗi bước chỉ thay file đích của mình sau khi hoàn tất. Nếu bị ngắt
khi tạo index, chạy lại `build_kb_i2t_index.py`; không cần chạy lại FACTUAL.

Với `kb_i2t_metadata.tmp.parquet` đã hoàn tất từ script cũ (đã chuyển sang
`Encoding captions`), đổi tên file thành `kb_i2t_metadata.parquet` và đặt vào
`I2T_KB_METADATA_PATH`, rồi chỉ chạy `build_kb_i2t_index.py`. Giữ nguyên nội dung và thứ tự
dòng. Mỗi process có thanh `Encoding captions` riêng, hiển thị số caption,
tốc độ caption/giây và thời gian còn lại cho phần dữ liệu của process đó.
Khi thay captions hoặc thứ tự dòng metadata, phải tạo lại index khớp trước khi retrieval.
Không chạy builder hoặc retrieval trong cùng thư mục output đồng thời với bước đang ghi file.

Kiểm tra offline (không tải trọng số FACTUAL) bằng:

```bash
python -m unittest discover -s tests -v
```

### 3.1. Tạo bản sao cues với tên entity đã chuẩn hoá

```bash
python script/shared/normalize_kb_entities.py
python script/shared/normalize_rag_context_entities.py --context path/to/context.parquet
```

Hai script chạy độc lập, có luồng đọc/ghi riêng:

- `normalize_kb_entities.py` chỉ đọc metadata tại `I2T_KB_METADATA_PATH`, không cần contexts.
- `normalize_rag_context_entities.py` nhận đường dẫn một file qua `--context`, không cần metadata KB.

Tên entity được tra nguyên cụm, phân biệt hoa/thường trong `src/shared/entity_aliases.json`;
có alias thì thay, không có thì giữ nguyên. Cả hai dùng `GraphLinearizer.linearize_facts()`
để tra aliases và dùng SimpleNLG
tạo lại **ba cột** `object_texts`, `attribute_texts`, `triplet_texts`. Attributes, predicates,
voice, các field khác, thứ tự cues/dòng/captions và schema metadata được giữ nguyên.
Không thay từ trong captions hay các cụm đã linearize; không gộp các entity trùng tên.

Đầu ra mặc định:

- Metadata mới nằm cạnh file gốc, thêm hậu tố `_aliases`: `kb_i2t_metadata_aliases.parquet`.
- Context mới nằm cạnh file gốc, thêm hậu tố `_aliases`: `<context_stem>_aliases.parquet`.

Script contexts xử lý đúng file được chỉ định, không phụ thuộc tên file hay split.
Có thể truyền file I2T hoàn chỉnh hoặc file ứng viên CLIP, miễn là có đủ các cột cues.
Muốn xử lý nhiều file, chạy lệnh riêng cho từng file.
Hai script không ghi đè file nguồn hoặc output đã tồn tại, đọc/ghi theo batch trên CPU,
không chạy lại FACTUAL, FAISS, encode captions hay chấm BLIP ITM.
Các dependency giống bước xây metadata, nhưng không tải trọng số mô hình.

Có thể chọn đường dẫn và batch size riêng:

```bash
python script/shared/normalize_kb_entities.py --metadata path/to/kb_i2t_metadata.parquet --output-metadata path/to/kb_i2t_metadata_aliases.parquet --batch-size 512
python script/shared/normalize_rag_context_entities.py --context path/to/context.parquet --output path/to/context_aliases.parquet --batch-size 512
```

`--context` là bắt buộc; `--output` là tuỳ chọn. Để dùng thư mục contexts mới cho
train/generate, xuất từng file với `--output` giữ tên file mà pipeline đang đọc trong
thư mục mới. Các file I2I nếu cần được sao chép riêng, không qua bước chuẩn hoá cues.

`--aliases` cho phép chọn file ánh xạ khác. Sau khi kiểm tra output, đặt đường dẫn
đến bản sao trong `.env` hoặc biến môi trường để các script dùng dữ liệu đã chuẩn hoá:

```dotenv
I2T_KB_METADATA_PATH=path/to/kb_i2t_metadata_aliases.parquet
RAG_CONTEXTS_SUBDIR=rag_contexts_aliases
```

`RAG_CONTEXTS_SUBDIR` chỉ là tên thư mục contexts (mặc định `rag_contexts`). Config
tự ghép `ARTIFACTS_DIR / RETRIEVAL_SAFE_NAME / RAG_CONTEXTS_SUBDIR`, nên đường dẫn
contexts tự theo retrieval model đã chọn. Dùng `RAG_CONTEXTS_SUBDIR` thay cho biến
đường dẫn đầy đủ `RAG_CONTEXTS_DIR` trong `.env`.

Không cần tạo lại FAISS index vì captions và thứ tự dòng metadata không thay đổi.
Các contexts mới đã giữ nguyên captions, CLIP/ITM scores và thứ tự truy hồi nên không
cần chạy lại `retrieve_i2t_kb.py` hoặc `score_i2t_kb.py`. Script không tự đổi cấu hình
train/generate sang dữ liệu mới.

## 4. Retrieve context RAG

Chạy FAISS trên CPU một lần để lưu ứng viên cho cả train/val/test:

```bash
python script/shared/retrieve_i2t_kb.py
```

Sau đó chấm BLIP ITM. Với một GPU:

```bash
python script/shared/score_i2t_kb.py
```

Trên Kaggle T4 ×2, chia các ảnh cho hai process bằng Accelerate:

```bash
accelerate launch --multi_gpu --num_processes 2 script/shared/score_i2t_kb.py
```

Chạy `python script/shared/extract_image_embeddings.py` trước để tạo image embeddings
cho train/val/test bằng `RETRIEVAL_OPENCLIP_MODEL_ID`. Script truy hồi đọc các embedding
đã lưu từ HDF5, chuẩn hóa L2 và tìm caption tương tự trong text FAISS index trên CPU.
Sau khi loại caption thuộc chính ảnh truy vấn, script giữ tối đa `I2T_RETRIEVAL_TOP_K=10`
caption theo điểm CLIP. Hai script chạy độc lập:

1. `retrieve_i2t_kb.py` chạy FAISS trong một process CPU cho toàn bộ train/val/test, ghi các file
   `train_i2t.clip.parquet`, `val_i2t.clip.parquet`, `test_i2t.clip.parquet`.
   Các file này giữ caption, semantic units và `clip_scores`, chưa có `itm_scores`.
2. `score_i2t_kb.py` đọc các file ứng viên đã lưu. Mỗi process tải BLIP lên GPU riêng,
   nạp đoạn query được chia cho mình vào RAM,
   bổ sung `itm_scores` theo batch GPU. Khi chấm xong cả đoạn mới ghi shard một lần,
   rồi main process ghép các shard theo đúng thứ tự query ban đầu.

Các file `.clip.parquet` được giữ lại để chạy lại ITM. Khi đổi `BLIP_ITM_IMAGE_BATCH_SIZE`
hoặc `BLIP_ITM_MODEL_ID`, chỉ chạy lại `score_i2t_kb.py`; script này không đọc FAISS index,
metadata của kho hoặc image embeddings HDF5. Khi thay kho, retrieval model hoặc top K,
chạy lại retrieval rồi chấm ITM. File `.clip.parquet` đã tạo xong bằng script cũ vẫn dùng được.
Thanh tiến trình hiển thị riêng FAISS và ITM; mỗi rank có thanh ITM riêng,
đếm số ảnh trong phần dữ liệu của rank đó và cập nhật khoảng mỗi 5 giây.
Tiến trình được in thành từng dòng có nhãn rank, không dùng vị trí con trỏ terminal
để tránh che mất tiến trình rank khác khi chạy qua notebook.
Kết quả hoàn chỉnh lưu vào:

- `artifacts/<retrieval-model-id>/rag_contexts/train_i2t_contexts.parquet`
- `artifacts/<retrieval-model-id>/rag_contexts/val_i2t_contexts.parquet`
- `artifacts/<retrieval-model-id>/rag_contexts/test_i2t_contexts.parquet`

Đầu vào gồm `train_image_embeddings.h5`, `val_image_embeddings.h5`,
`test_image_embeddings.h5` trong `IMAGE_EMBEDDINGS_DIR`, cùng `kb_i2t_index.faiss`
và `kb_i2t_metadata.parquet` trong thư mục KB của cùng model. Mỗi file HDF5 có
`imgids [N]` và `features [N, D]` đã qua CLIP projection. Caption thuộc chính ảnh
truy vấn được loại khỏi kết quả. Trong tên thư mục model, bỏ prefix `hf-hub:`
và thay `/` bằng `-` (ví dụ `timm-vit_large_patch14_clip_224.openai`).

Parquet đầu ra có `imgid` của ảnh truy vấn và `retrieval_imgids` là danh sách ID ảnh
của từng caption truy hồi, cùng thứ tự với `captions`, `tokens`, `objects`
và `clip_scores`. Cột `itm_scores` chứa xác suất match của BLIP,
`softmax([non_match, match])[1]`, cùng thứ tự với các caption. Bước này bổ sung
điểm ITM; thứ tự caption vẫn theo CLIP. Một ID có thể xuất hiện nhiều lần nếu lấy nhiều caption của ảnh đó.
Với KB mới, kết quả còn giữ `attributes`, `triplets`,
`object_texts`, `attribute_texts`, `triplet_texts`, cùng thứ tự caption truy hồi.
Script vẫn đọc được KB cũ chưa có các cột bổ sung.

BLIP cần ảnh gốc tại `IMAGES_PATH / filepath / filename`. Đường dẫn được tra từ
`imgid`, `filepath`, `filename` trong `train_df.parquet`, `val_caption_df.parquet` và
`test_df.parquet`; không dùng caption tham chiếu của validation/test để chấm điểm.
Các dependency cần cho bước này: `torch`, `transformers`, `open_clip_torch`, `accelerate`, `Pillow`,
`faiss-cpu`, `h5py`, `numpy`, `pandas`, `pyarrow`, `tqdm` và `python-dotenv`.

Cấu hình trong `src/shared/config.py`, có thể ghi đè bằng môi trường hoặc `.env`:

```dotenv
BLIP_ITM_MODEL_ID=Salesforce/blip-itm-large-coco
I2T_RETRIEVAL_TOP_K=10
BLIP_ITM_IMAGE_BATCH_SIZE=2
```

Có thể đổi sang `Salesforce/blip-itm-base-coco` mà không sửa code chấm điểm.
`BLIP_ITM_IMAGE_BATCH_SIZE` là số ảnh query chấm cùng lúc trên mỗi GPU, độc lập
với batch tìm kiếm FAISS. Tổng số cặp trong một batch ITM bằng tổng số caption
truy hồi thực tế của nhóm ảnh đó; ví dụ 2 ảnh, mỗi ảnh 10 caption thì có 20 cặp.
Batch cuối có thể ít ảnh hơn; ảnh không có caption nhận danh sách điểm rỗng.
Nhóm chỉ có một ảnh gọi `score()`, dùng `expand()` chia sẻ đặc trưng ảnh cho
các caption. Nhóm nhiều ảnh gọi `score_batch()`.
Script dùng `PartialState()` và dtype mặc định của model, không bật autocast hay ép FP16.
Thời gian chờ đồng bộ được đặt là 24 giờ để rank hoàn tất sớm không bị timeout NCCL
10 phút trong khi rank khác còn chấm ITM hoặc ghi shard. Mỗi rank in log khi nạp dữ liệu,
bắt đầu chấm, ghi shard và chờ đồng bộ; mỗi rank hiển thị thanh tiến trình riêng.

Mỗi process load một BLIP trên `state.device`, encode nhóm ảnh có caption trong
một lượt và giữ toàn bộ CLS/patch features trên GPU. Với nhóm nhiều ảnh, `repeat_interleave()` tạo
tensor đặc trưng theo đúng các cặp ảnh–caption để text encoder chấm điểm.
Điểm được tách lại theo từng ảnh và giữ thứ tự CLIP. Features được giải phóng
khi chấm xong nhóm ảnh; không lưu cache xuống đĩa. VRAM tăng theo tổng số cặp,
nên bắt đầu với 2 ảnh/GPU rồi đo tốc độ và VRAM trước khi tăng batch.

Các process xử lý những đoạn ảnh liên tiếp, ghi từng batch vào Parquet shard
tạm riêng. Rank 0 ghép shard theo thứ tự ảnh gốc trong HDF5 và chỉ thay file đích
khi ghi xong. Metadata của Parquet lưu ID checkpoint BLIP, revision nếu có,
encoder truy hồi và định nghĩa điểm ITM. Không chạy đồng thời nhiều lệnh truy hồi
ghi vào cùng các file output.

## 5. Train và generate text RAG

text RAG giữ kiến trúc text RAG của V1: các caption truy hồi được encode bằng embedding
dùng chung với decoder và một Transformer encoder, sau đó nối với visual memory.
Visual projector của text RAG dùng `Linear → LayerNorm` để chuẩn hóa token ảnh trước khi nối.
text RAG đọc cột `tokens` đã tách sẵn từ các file RAG context hiện tại, nối các caption
bằng `<eos>` mà không tokenize lại từ `captions`, và chuẩn hóa training loss
theo tổng số target token hợp lệ trên tất cả process trước khi backward.

Đặt một `RUN_MODE` riêng trong `.env` (ví dụ `text_rag_l14`) để checkpoint và kết quả
không dùng chung với các phiên bản trước, rồi chạy:

```bash
accelerate launch script/text_rag/train.py
accelerate launch script/text_rag/generate_captions.py
python script/shared/evaluate.py
```

Tất cả script train và generate (cả biến thể `--no-input-image`) dùng chung `SEED`
từ config, đọc biến môi trường `SEED` và mặc định `42`. Có thể đặt trong `.env`:

```dotenv
SEED=42
```

Các script gọi `setup_reproducibility(SEED)` trong `src/shared/utils.py`.
Hàm đặt seed bằng `set_seed(SEED)` và bật chế độ tính toán xác định với
`torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark=False`
và `torch.backends.cudnn.deterministic=True`.
Hàm tự đặt `CUBLAS_WORKSPACE_CONFIG=:4096:8` trước khi đặt seed. Các script gọi
hàm trước khi tạo `Accelerator` hoặc thực hiện phép tính CUDA, nên không cần đặt
biến này thủ công trong notebook Kaggle. Khi khởi động, log ghi
seed, các cờ xác định, phiên bản PyTorch/CUDA, số process và precision để đối chiếu.
DataLoader train của các phiên bản này dùng `seed_worker` và generator riêng từ
`create_seeded_generator(SEED)`;
cả hai helper cũng nằm trong `src/shared/utils.py`.

Để kiểm tra tính lặp lại, dùng cùng code, dữ liệu, hyperparameter, phiên bản thư viện,
số GPU/process và precision; mỗi lần train từ đầu dùng một `RUN_MODE` mới để tránh
resume checkpoint. Nếu gặp phép toán không hỗ trợ chế độ xác định, script sẽ báo
`RuntimeError`; cần xử lý phép toán đó thay vì bỏ qua lỗi hoặc chỉ bật cảnh báo.
Chế độ này có thể làm train chậm hơn và không bảo đảm kết quả giống hệt giữa các
phiên bản PyTorch hay môi trường khác nhau.

text RAG cần visual features HDF5 của ảnh gốc và các file `*_i2t.parquet` được
tạo ở bước 4. Các tham số chính là `TOP_K_CAPTIONS`, `CTX_TOKENS_PER_CAPTION`
và `CTX_NLAYERS`. Mặc định `MAX_CTX_LENGTH` được tính bằng
`TOP_K_CAPTIONS * CTX_TOKENS_PER_CAPTION + TOP_K_CAPTIONS` (hiện tại `4 * 22 + 4 = 92`).
Context chèn `<eos>` giữa các caption; đây là giới hạn tổng chiều dài, không bắt buộc
mỗi caption phải đủ 22 token. Vẫn có thể đặt
trực tiếp `MAX_CTX_LENGTH` trong `.env` nếu muốn dùng một giới hạn cố định.
Caption mục tiêu và câu sinh vẫn dùng `MAX_LENGTH=40`, độc lập với chiều dài context.

`TEXT_RAG_CAPTION_SORT_BY=itm` là mặc định: text RAG chọn caption theo ITM score.
Để lấy `TOP_K_CAPTIONS` caption theo thứ tự CLIP đã lưu như cách cũ, đặt trong `.env`:

```dotenv
TEXT_RAG_CAPTION_SORT_BY=clip
```

Với `itm`, text RAG sắp xếp toàn bộ nhóm caption đã truy hồi theo `itm_scores` giảm dần,
rồi lấy `TOP_K_CAPTIONS` trước khi ghép và cắt context. Khi điểm bằng nhau,
giữ thứ tự CLIP. Tùy chọn áp dụng cho cả train, validation và generate của text RAG;
multimodal RAG cũng dùng cùng biến cấu hình khi train và generate, kể cả `--no-input-image`.
File `*_i2t.parquet` phải có `itm_scores`
hợp lệ và cùng số phần tử với `tokens`; thiếu hoặc lệch điểm sẽ báo lỗi.
Không cần chạy lại truy hồi nếu các file đã có cột này. Dùng cùng lựa chọn khi train
và generate, và đặt `RUN_MODE` riêng khi so sánh hai cách chọn caption.

## 6. Train và generate multimodal RAG kết hợp ảnh và caption

multimodal RAG chọn độc lập các ảnh liên quan tốt nhất và các caption tốt nhất từ hai file
`*_i2i.parquet` và `*_i2t.parquet` hiện có. Không yêu cầu caption
phải thuộc các ảnh liên quan đã chọn, và không cần gộp hai knowledge base.
Nếu chưa có kết quả truy hồi ảnh, tạo image KB bằng
`python script/shared/build_image_kb.py`, rồi chạy `python script/image_rag/build_related_images.py`.

Memory đưa vào decoder có thứ tự:

```text
[patch tokens ảnh gốc, CLS tokens ảnh liên quan, caption tokens qua text encoder]
```

Hai nhánh ảnh dùng chung projector `Linear → LayerNorm`. multimodal RAG có text encoder, decoder và hàm
encode context riêng trong `src/multimodal_rag`, không import các phiên bản trước;
word embedding được dùng chung giữa context và decoder.
Padding mask chỉ che các vị trí padding của caption context. Mặc định bỏ CLS của
ảnh gốc; có thể bật qua `include_cls_token` khi gọi model, engine hoặc inference.

Đặt `RUN_MODE=multimodal_rag_l14` trong `.env`, rồi chạy:

```bash
accelerate launch script/multimodal_rag/train.py
accelerate launch script/multimodal_rag/generate_captions.py
python script/shared/evaluate.py
```

Dùng `RUN_MODE` riêng cho từng thí nghiệm để tách checkpoint và kết quả.
`TOP_K_RAG_IMAGES` điều khiển số CLS ảnh liên quan, còn `TOP_K_CAPTIONS` điều khiển
số caption. Hai giá trị độc lập và không được vượt số kết quả có trong parquet.
Với visual features B/32, K ảnh = 4 và context length = 92, memory có
`49 + 4 + 92 = 145` vị trí, tính cả padding context.

Cần visual features của ảnh gốc theo từng split và `train_visual_features.h5`
để đọc CLS ảnh liên quan, kể cả khi validation hoặc generate trên tập test.
Các visual features phải được trích bằng cùng `VISUAL_ENCODER_MODEL`;
image embeddings dùng cho retrieval không thay thế được visual features này.
Training loss được chuẩn hóa theo tổng số target token hợp lệ trên tất cả process
trước khi backward như text RAG.

### multimodal RAG không dùng đặc trưng ảnh đầu vào

Biến thể `MultimodalRAGCaptionerNoInputImage` trong `src/multimodal_rag/models/rag_no_input_image.py`
chỉ đưa CLS token của ảnh liên quan và token caption đã qua Transformer encoder
vào memory của decoder:

```text
[CLS tokens ảnh liên quan, caption tokens qua text encoder]
```

Đặt `RUN_MODE=multimodal_rag_no_input_image` trong `.env` để huấn luyện từ đầu với
checkpoint và kết quả riêng, rồi dùng cùng tùy chọn cho train và generate:

```bash
accelerate launch script/multimodal_rag/train.py --no-input-image
accelerate launch script/multimodal_rag/generate_captions.py --no-input-image
python script/shared/evaluate.py
```

Biến thể này không đọc visual features của ảnh đầu vào. Vẫn cần
`train_visual_features.h5` để lấy CLS của các ảnh liên quan và các file kết quả
truy hồi ảnh/caption của từng split. Ảnh đầu vào vẫn quyết định kết quả truy hồi;
đặc trưng của ảnh đó không được đưa trực tiếp vào model sinh caption.
Với K ảnh = 4 và context length = 92, memory có `4 + 92 = 96` vị trí,
tính cả padding context. Projector, text encoder và decoder giữ cùng cấu trúc
với multimodal RAG để so sánh ảnh hưởng của việc bỏ nhánh ảnh đầu vào.

## 7. Train, generate va evaluate bang visual features

Sau khi da co ca ba file H5, train va sinh caption khong can doc anh hay tai
CLIP vision encoder nua:

Ví dụ baseline, đặt `RUN_MODE=baseline` trong `.env`, rồi chạy:

```bash
accelerate launch script/baseline/train.py
accelerate launch script/baseline/generate_captions.py
```

Baseline giữ nguyên kiến trúc và định dạng state dict của V4 baseline cũ. Để tiếp tục
dùng checkpoint hoặc kết quả cũ, giữ nguyên `RUN_MODE` của lần chạy đó
(ví dụ `v4_baseline_precomputed`); không cần di chuyển hay đổi tên checkpoint.

Hai lenh phai dung cung `RUN_MODE` de dung chung checkpoint. `RUN_MODE` moi
tranh resume nham checkpoint cu duoc train theo duong online-encoder. Feature
files can co format `imgids` va `features` nhu mo ta o `ARTIFACTS.md`; code se
kiem tra moi `imgid` trong split deu co feature truoc khi train.

Cuoi cung chay `evaluate.ipynb` de tinh BLEU, METEOR, ROUGE-L, CIDEr va SPICE
tu prediction JSON. Notebook nay khong encode anh; phan hien thi mau van can
`IMAGES_PATH` neu muon xem anh goc.

## 8. Learning rate: linear warmup và cosine decay

Baseline, image RAG, text RAG và multimodal RAG (kể cả `--no-input-image`) dùng
AdamW với scheduler có sẵn của Transformers:
`get_cosine_with_min_lr_schedule_with_warmup_lr_rate`. Cấu hình mặc định:

```dotenv
LEARNING_RATE=1e-4
WARMUP_RATIO=0.05
WARMUP_START_FACTOR=0.01
MIN_LR_RATIO=0.05
```

`LEARNING_RATE` là LR đỉnh. Scheduler tăng tuyến tính từ 1% LR đỉnh trong 5% đầu
quá trình, sau đó giảm theo cosine đến 5% LR đỉnh. Ví dụ:
`1e-6 → 1e-4 → 5e-6`.

Accelerate mặc định dùng `split_batches=False`, nên `BATCH_SIZE` áp dụng trên mỗi
GPU. `total_updates` lấy từ số batch mỗi process sau khi Accelerate chuẩn bị
DataLoader, nhân với số epoch. Accelerate bọc scheduler trong
`AcceleratedScheduler`; mỗi optimizer update thành công, wrapper tiến scheduler
bên trong theo số process. Helper trong `src/shared/scheduler.py` quy đổi số bước
cho wrapper và chuyển cấu hình sang API Transformers; thư viện tính đường cong LR.

Engine gọi `scheduler.step()` sau `optimizer.step()`. Wrapper xử lý các bước chưa
đồng bộ và trường hợp optimizer bỏ qua update do mixed precision. Log hiển thị LR
và số optimizer update; validation không tiến scheduler.

Checkpoint lưu state và cấu hình scheduler để kiểm tra khi resume. Giữ nguyên LR
đỉnh, các tỉ lệ, tổng số epoch và số process để tiếp tục cùng lịch. Checkpoint cũ
chưa có state scheduler vẫn dùng được để nạp weights và inference; để train theo
lịch mới, bắt đầu `RUN_MODE` mới.

Chạy kiểm tra scheduler và checkpoint bằng:

```bash
python -m unittest discover -s tests -v
```

## Cấu hình đường dẫn chính

Các biến được định nghĩa trong `src/shared/config.py`:

| Biến | Mặc định |
| --- | --- |
| `DATASET_COCO_PATH` | `dataset/mscoco/dataset_coco.json` |
| `COCO_ANNOTATIONS_DIR` | thư mục `annotations` cạnh `DATASET_COCO_PATH` |
| `IMAGES_PATH` | `dataset/mscoco/images` |
| `ARTIFACTS_DIR` | `artifacts` |
| `VISUAL_FEATURES_DIR` | `artifacts/visual_features` |
| `CHECKPOINTS_DIR` | `artifacts/checkpoints` |
| `RUN_MODE` | `baseline` |

Có thể ghi đè bằng biến môi trường hoặc file `.env`.
Checkpoint của mỗi lần chạy nằm trong `CHECKPOINTS_DIR/seed_<SEED>/<RUN_MODE>/`.
`CHECKPOINTS_DIR` là thư mục gốc; thư mục seed và run mode được nối tự động.

## 9. Semantic Cue Fusion: fusion patch ảnh với cues

Thuật ngữ **retrieved semantic cues** (gợi ý ngữ nghĩa truy hồi) thay cho facts:
đây là thông tin từ captions truy hồi, không bảo đảm xuất hiện trong ảnh query.
Ba thư mục pipeline được đổi tên như sau, trong cả `src` và `script`:

| Tên cũ | Tên hiện tại |
| --- | --- |
| `fact_fusion` | `semantic_cue_fusion` |
| `fact_fusion_prefix` | `semantic_cue_fusion_prefix` |
| `fact_fusion_prefix_segment` | `semantic_cue_fusion_prefix_segment` |

Các thành phần dùng chung nằm trong `src/shared/cues`; biến/hàm dùng `cue` hoặc
`cues`, như `cue_features`, `cue_memory`, `load_rag_cue_lookup`, `tokenize_cue`
và `CachedCLIPCueEncoder`. Các pipeline thí nghiệm khác giữ tên thư mục hiện tại
và cập nhật chỗ gọi các thành phần dùng chung. Logic tính toán và schema dữ liệu
không thay đổi, gồm `object_texts`, `attribute_texts`, `triplet_texts`.

Config dùng `CUE_FUSION_NLAYERS`, `CUE_TEXT_BATCH_SIZE`,
`CUE_PREFIX_TOKENS_PER_CAPTION`, `CUE_CTX_TOKENS_PER_CAPTION`; cập nhật env sang
các tên mới này.
`MAX_CUE_PREFIX_LENGTH` và `MAX_CUE_CTX_LENGTH` vẫn được tính theo top-k.

Không chuyển đổi trọng số hoặc metadata của checkpoint mang tên cũ. Train lại
với tên mới và đặt `RUN_MODE` riêng cho thí nghiệm mới. Thư mục kết quả và
checkpoint lịch sử không được tự đổi tên.

Pipeline riêng trong `src/semantic_cue_fusion` và `script/semantic_cue_fusion` dùng các file
`TRAIN_I2T_PATH`, `VAL_I2T_PATH`, `TEST_I2T_PATH` trong `RAG_CONTEXTS_DIR`.
Mỗi dòng context được nối với ảnh query bằng `imgid`. Các cột `object_texts`,
`attribute_texts`, `triplet_texts` chứa danh sách cues theo từng caption retrieval.

Dataset sắp xếp caption bằng `TEXT_RAG_CAPTION_SORT_BY`, chọn `TOP_K_CAPTIONS`,
rồi gom cues theo thứ tự caption và lần lượt object/attribute/triplet.
Chuỗi được trim và gộp whitespace; cues trùng nhau bị loại, giữ lần xuất hiện đầu.
Giữ phân biệt hoa/thường và lấy toàn bộ cues duy nhất của các caption đã chọn.
Với `itm`, điểm phải hữu hạn và căn hàng với caption; khi bằng điểm giữ thứ tự CLIP.
Với `clip`, giữ thứ tự retrieval đã lưu. Thiếu context hoặc cột cues sẽ báo lỗi.

CLIP Text dùng `CLIPTextModelWithProjection` và tokenizer của `VISUAL_ENCODER_MODEL`.
Encoder được đóng băng và chạy eval, trả về một projected text embedding gốc cho mỗi cue,
không L2 normalize. Kích thước vector được đọc từ model, không cố định 512.
Cue vượt giới hạn token của CLIP sẽ báo lỗi thay vì bị cắt âm thầm.

Cache lười lưu vector CLIP FP32 trong RAM CPU, tra bằng chuỗi cue đã chuẩn hóa.
Mỗi process sở hữu encoder và cache riêng; train và validation dùng chung cache của process đó.
Trong mỗi batch, encoder chỉ xử lý các chuỗi chưa có trong cache, gom cache misses thành
các nhóm tối đa `CUE_TEXT_BATCH_SIZE` phrases. CLIP Text chạy trên `accelerator.device`,
không autocast; các vector cần dùng được gom và chuyển lên GPU theo batch.
Cache tồn tại trong thời gian process chạy; generate hoặc restart tạo cache mới.
Cache và trọng số CLIP Text nằm ngoài captioner, không được lưu vào checkpoint của captioner.
Projector trainable được tính lại mỗi batch từ vector CLIP đã cache.

Luồng memory:

```text
Ảnh query: HDF5 CLS + patches → bỏ CLS (mặc định) → Linear → LayerNorm → V
Cues: CLIP embedding từ cache → Linear riêng → LayerNorm → F

A      = MultiHeadAttention(Q=V, K=F, Value=F, cue_padding_mask)
H      = LayerNorm(V + Dropout(A))
memory = LayerNorm(H + Dropout(FFN(H)))
```

FFN có chiều ẩn `4 * DMODEL`. Mặc định một block; `CUE_FUSION_NLAYERS` điều chỉnh số block.
Các block dùng `NHEADS` và `DROPOUT` hiện có. Số token memory bằng số patch ảnh;
caption tokens và CLS của ảnh retrieval không tham gia memory.
Cue padding được che trong attention. Ảnh không có cue sau khi chọn loại cues,
top K caption và khử trùng dùng trực tiếp patch ảnh sau visual projector làm memory;
riêng mẫu đó bỏ qua toàn bộ fusion blocks.
Model, engine train/eval và hàm generate nhận cờ `include_cls_token` (mặc định `False`)
để giữ CLS nếu thí nghiệm cần dùng token này.

Đặt một `RUN_MODE` mới trong `.env`, ví dụ:

```dotenv
RUN_MODE=semantic_cue_fusion_itm_42
FUSION_CONTEXT_TYPE=cues
FUSION_CUE_TYPES=objects,attributes,triplets
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

### Ablation: chọn loại cues

`FUSION_CUE_TYPES` áp dụng cho `semantic_cue_fusion` khi `FUSION_CONTEXT_TYPE` chứa `cues`.
Giá trị mặc định `objects,attributes,triplets` giữ đủ ba loại. Ví dụ bỏ attributes:

```dotenv
RUN_MODE=semantic_cue_fusion_objects_triplets_itm_42
FUSION_CONTEXT_TYPE=cues
FUSION_CUE_TYPES=objects,triplets
```

Config ánh xạ tên sang `object_texts`, `attribute_texts`, `triplet_texts`, luôn gom theo
thứ tự chuẩn objects → attributes → triplets, không phụ thuộc thứ tự tên trong `.env`.
Sort và top-k vẫn thực hiện trước khi gom, chuẩn hoá whitespace và loại trùng các cues
thuộc những loại đã chọn. Tên không hợp lệ, danh sách rỗng hoặc tên lặp sẽ báo lỗi.
Trong chế độ chỉ dùng `cues`, ảnh không còn cue nào sau khi lọc vẫn được giữ và dùng visual-only memory;
không thay đổi top-k hay loại cues. Batch có mẫu có/rỗng cues chỉ fusion các mẫu có
cues; batch rỗng toàn bộ không gọi cue attention. CLIP Text không encode danh sách
rỗng. Cơ chế này áp dụng cho train, chọn checkpoint và generate offline/online của
Semantic Cue Fusion. Các thành phần dataset, CLIP Text encoder và fusion trong shared
xử lý danh sách cues rỗng mặc định, không cần cờ bật/tắt riêng. Thiếu record context,
sai shape hay chuỗi cue không hợp lệ vẫn báo lỗi.

Hai script train của Semantic Cue Fusion dùng `find_unused_parameters=True` cho DDP
vì batch không có cues sẽ không dùng tham số cue projector/fusion. Không đổi trọng số,
tên tham số hoặc kích thước checkpoint; nhánh có cues giữ nguyên cách fusion.

Giữ nguyên lựa chọn trong train, chọn checkpoint và generate. `fusion_cue_types`
được lưu trong `model_config` của checkpoint từng epoch và training log, đồng thời
ghi vào báo cáo chọn checkpoint và inference log. Chọn checkpoint/generate kiểm tra
lựa chọn này với metadata đã lưu. Trong chế độ `captions`, biến bị bỏ qua và metadata
`fusion_cue_types` là `null`.

### Ablation: fusion với caption nguyên văn

Riêng pipeline `semantic_cue_fusion` nhận `FUSION_CONTEXT_TYPE=cues`, `captions`
hoặc `cues,captions` (mặc định `cues`). Giá trị là danh sách phân cách bằng dấu phẩy;
config bỏ whitespace, chuyển về chữ thường và chuẩn hoá thứ tự thành `cues,captions`.
Vì vậy `captions,cues` tương đương `cues,captions`. Tên lặp/rỗng/không hợp lệ sẽ báo lỗi.
Với `cues`, quy trình chọn và loại trùng giữ nguyên như trên.
Với `captions`, dataset chọn cùng top-k sau sort nhưng lấy trực tiếp cột `captions`:
mỗi caption nguyên văn là một chuỗi cho CLIP Text, không ghép các caption,
không tách thành cues và không loại các slot caption trùng. Cache vẫn chỉ encode
mỗi chuỗi duy nhất một lần, nhưng mỗi caption được chọn vẫn giữ một slot trong fusion.
Encoder hiện có chỉ chuẩn hoá whitespace; giữ nguyên từ, dấu câu và hoa/thường.

Mỗi chuỗi tạo một projected CLIP text vector, qua cùng cue projector và làm K/V
cho fusion với patch ảnh làm Q. Không thêm token caption vào memory decoder.
Số vector caption tối đa bằng `TOP_K_CAPTIONS`, còn số vector cues phụ thuộc dữ liệu.
Caption vượt giới hạn token CLIP vẫn báo lỗi, không bị cắt âm thầm.

Ví dụ `.env` cho caption fusion:

```dotenv
RUN_MODE=semantic_cue_fusion_captions_itm_42
FUSION_CONTEXT_TYPE=captions
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
SEED=42
```

Để fusion đồng thời captions và cues:

```dotenv
RUN_MODE=semantic_cue_fusion_cues_captions_itm_42
FUSION_CONTEXT_TYPE=cues,captions
FUSION_CUE_TYPES=objects,attributes,triplets
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
```

Sort và top-k chạy một lần; captions và cues lấy từ đúng cùng các record đã chọn.
Danh sách context gồm cues đã dedup trước, rồi các caption nguyên văn giữ nguyên slot
(kể cả caption trùng). Nếu một chuỗi caption trùng với một cue, hai slot vẫn được giữ.
CLIP Text/cache dùng chung, mỗi slot tạo một vector và cùng đi qua cue projector hiện có.
K/V của fusion có `N_cues + K_captions` vectors; memory đưa vào decoder vẫn giữ số patch ảnh.
Không có cues thì fusion với captions; không ghép nhiều chuỗi thành một câu trước CLIP.
Hàm chọn context `select_contexts` nằm trong `src/shared/cues/dataset.py`, dùng chung cho offline/online.
Cả ba chế độ đều dùng `load_rag_context_lookup` và dataset trong shared; `load_rag_cue_lookup`
giữ API cũ và gọi lại hàm chung với chế độ `cues`, kể cả khi cần trả thêm indices.
Train lại bằng `RUN_MODE` mới để đánh giá cấu hình kết hợp.

Dùng lại `train_save_epochs.py`, `select_checkpoint.py`, `generate_captions.py`
trong `script/semantic_cue_fusion/`. Giữ nguyên loại context trong cả ba bước;
loại này được lưu trong `model_config` của checkpoint từng epoch, `training_log.json`,
`checkpoint_scores.json` và `inference_log.json`. Chọn checkpoint và generate sẽ báo lỗi
nếu loại context khác metadata lúc train. Khi so sánh, dùng chung vocabulary (bao gồm token IDs),
seed, sort, top-k và các siêu tham số khác. Đặt `RUN_MODE` mới cho từng lượt chạy.
Các pipeline Prefix, Segment và các pipeline khác không sử dụng biến này.

`CUE_TEXT_BATCH_SIZE` đếm chuỗi tri thức chưa cache, độc lập với `BATCH_SIZE` đếm ảnh/caption mẫu
trên mỗi GPU. Visual features HDF5 phải được trích bằng cùng `VISUAL_ENCODER_MODEL`
dùng cho CLIP Text. Giữ cùng model, vocabulary, sort, top K và kiến trúc khi resume/generate.
Checkpoint/kết quả vẫn được tách theo `RUN_MODE` như các pipeline khác.

```bash
accelerate launch script/semantic_cue_fusion/train.py
accelerate launch script/semantic_cue_fusion/generate_captions.py
python script/shared/evaluate.py
```

Train dùng teacher forcing; generate gọi `encode_memory()` một lần cho mỗi batch rồi
beam search bằng decoder dùng chung. Optimizer, warmup/cosine, checkpoint và chuẩn hóa
loss theo tổng số token hợp lệ trên các process dùng cùng cơ chế của các pipeline hiện có.

Causal mask và target padding mask trong decoder shared dùng boolean: `True` là
vị trí bị che. Semantic Cue Fusion, Cue Token, Cue Attribute và Cue Fusion Cue Bias cùng
dùng quy ước này. Việc chuẩn hóa từ mask float không đổi tên/kích thước trọng số,
nên checkpoint cũ vẫn load được. Để tái lập đúng số liệu cũ, lưu phiên bản code
đã dùng; sai số số học nhỏ vẫn có thể xuất hiện khi đổi cách biểu diễn mask.

### Sinh caption online từ ảnh gốc: MSCOCO hoặc Flickr30k

`generate_captions_online.py` dùng checkpoint Semantic Cue Fusion, vocabulary và
caption KB hiện có. Luồng chạy: đọc ảnh → encode patch ảnh và embedding truy hồi →
FAISS → sort CLIP hoặc BLIP ITM → lấy top-k → encode cues → fusion → beam search.
Không cần trích HDF5 hoặc lưu RAG contexts trước. Script generate offline vẫn dùng như cũ.

`OnlineCaptionRetriever` trong `src/shared/retrieval.py` thực hiện truy hồi, sort và
lấy top-k một lần, trả về các record metadata đã chọn cho từng ảnh. Phần lấy cues/captions,
chuẩn hoá và dedup nằm riêng trong `src/semantic_cue_fusion/inference_online.py`;
retriever dùng chung không phụ thuộc loại context hay kiến trúc fusion.

Đầu vào online dùng `INFERENCE_DF_PATH` (mặc định `TEST_DF_PATH`) và `IMAGES_DIR`
(nhận từ env `IMAGES_PATH`). Dataframe cần `imgid`, `filepath`,
`filename`; Flickr30k có `filepath=""`, còn MSCOCO thường là `val2014`.

Ví dụ chạy MSCOCO trên Kaggle:

```dotenv
INFERENCE_DF_PATH=/kaggle/working/artifacts/splits/test_df.parquet
IMAGES_PATH=/kaggle/input/mscoco/images
RESULT_DIR=/kaggle/working/artifacts/results/mscoco/semantic_cue_fusion
```

Hoặc chạy Flickr30k:

```dotenv
INFERENCE_DF_PATH=/kaggle/working/artifacts/splits/flickr30k_test_df.parquet
IMAGES_PATH=/kaggle/input/flickr30k-test/images
RESULT_DIR=/kaggle/working/artifacts/results/flickr30k/semantic_cue_fusion
```

Giữ `VOCAB_PATH`, cấu hình model, loại context, loại cues, sort và top-k đúng như lúc
train checkpoint. `I2T_KB_FAISS_INDEX_PATH` và `I2T_KB_METADATA_PATH` vẫn trỏ tới KB
COCO train; không dựng lại KB từ Flickr30k. `imgid` trùng số giữa hai dataset không
bị xem là cùng ảnh để loại khỏi kết quả truy hồi. Caption tham chiếu trong test dataframe
không được dùng khi sinh câu.

Luồng này truy hồi từ KB COCO train cho MSCOCO test hoặc dữ liệu ngoài COCO.
Không dùng nó để truy vấn lại ảnh train đang có trong KB nếu cần loại self captions.

```bash
accelerate launch script/semantic_cue_fusion/generate_captions_online.py
python script/shared/evaluate.py --skip-chair
```

Với MSCOCO test mặc định, chấm điểm bằng `python script/shared/evaluate.py`.

Đường dẫn đọc trực tiếp từ config: `INFERENCE_DF_PATH`, `IMAGES_DIR`,
`BEST_CHECKPOINT_PATH` và `PREDICTIONS_PATH`. Checkpoint nằm tại
`CHECKPOINTS_DIR/seed_<SEED>/<RUN_MODE>/best_checkpoint.pth`; predictions nằm trong `RESULT_DIR`.
Chỉ dùng `--log-path` nếu cần đổi nơi ghi log. Predictions có `imgid`, `caption`,
và chỉ thêm `cocoid` khi test dataframe có cột đó.
Env chọn dataframe là `INFERENCE_DF_PATH`; thư mục ảnh dùng lại `IMAGES_PATH` có sẵn,
không cần biến thư mục ảnh hay argument đường dẫn riêng cho inference.

Mặc định **tắt cache cue embeddings** giữa các batch; thêm `--use-cache` để bật
cache lười trong RAM CPU riêng cho mỗi process. `--no-use-cache` tắt tường minh.
Chuỗi trùng trong cùng batch vẫn chỉ encode một lần. Cache mặc định của các luồng
train/generate offline không đổi.

Log mặc định là `inference_log.json` ở root dự án. Thời gian bao gồm đọc/biến đổi ảnh,
encode ảnh, truy hồi, ITM nếu dùng, encode cues, fusion, beam search và gather kết quả;
không gồm khởi tạo/load model, load KB, ghi JSON hay chấm metrics. Không warm-up trước
khi đo; log ghi rõ cache và cấu hình chạy. Phép biến đổi ảnh dùng lại code trích xuất
hiện có; cả hai encoder ảnh online dùng FP32 trên CUDA và CPU. Fusion/decoder vẫn
theo cấu hình mixed precision của Accelerate.

### Đo FLOPs và latency từng thành phần

Chạy một process bằng `python`, không dùng multi-GPU Accelerate:

```bash
python script/semantic_cue_fusion/profile_flops.py
```

Script dùng checkpoint, vocabulary, KB, ảnh và `INFERENCE_DF_PATH` từ config.
Mặc định lấy 100 ảnh đầu tiên, batch size 1, không dùng DataLoader workers và tắt
cache cue embeddings. Đếm FLOPs trên 100 ảnh, warm-up 10 lượt không bật counter,
rồi đo latency riêng trên cùng 100 ảnh. Có thể đổi số ảnh, warm-up và output:

```bash
python script/semantic_cue_fusion/profile_flops.py --num-images 100 --warmup-batches 10 --output flops_latency_profile.json
```

JSON mặc định lưu tại root project, gồm từng ảnh, từng khối, FLOPs theo module,
operator chưa được counter xử lý, thống kê thời gian và kiểm tra workload giữa hai
lượt đo. Projectors được tính trong fusion. `caption_generation` đo chung toàn bộ
beam search (mọi lần chạy decoder), chuyển token IDs về CPU và giải mã thành câu.
`faiss_retrieval` đo chung chuyển query sang CPU/NumPy, chuẩn hoá L2, FAISS search
và lấy metadata trong một timer; không gồm OpenCLIP encoder hay BLIP ITM.
FLOPs của hàng này ghi `null`, không cộng vào tổng FLOPs neural. Giá trị theo
module có bao gồm module con, không cộng các cấp lại với nhau.

`Params (M)` hiển thị số tham số theo triệu; JSON lưu số nguyên chính xác tại
`component_parameters`. Script chỉ đếm một lần ngoài timer, bao gồm cả tham số
đóng băng và không đếm buffers. OpenCLIP chỉ tính vision tower; BLIP ITM chỉ tính
`vision_model`, `text_encoder` và `itm_head`, bỏ các projection heads cho contrastive
learning không sử dụng. Cue Fusion gồm hai projectors và fusion blocks; Caption
Generation gồm toàn bộ decoder, embedding và vocabulary projection. Tham số dùng
chung trong một component chỉ đếm một lần, không nhân theo batch size hay beam size.
Các bước không có tham số neural và BLIP ITM khi bị bỏ qua hiển thị `--` (`null` trong JSON).

`blip_itm` đo riêng chuẩn bị ảnh/text và chấm điểm ITM; nếu sort bằng CLIP thì
bỏ bước này. `context_selection` có timer riêng cho sort/chọn top-k captions và
lấy/dedup context; FLOPs ghi `null` vì đây là xử lý CPU ngoài counter neural.

`image_loading` đo đọc/giải mã ảnh và chuyển RGB dùng chung một lần cho hai
encoder ảnh. Latency của `visual_encoder` và `retrieval_image_encoder` bao gồm
tiền xử lý riêng, chuyển tensor lên device và forward của từng encoder. FLOPs
của hai hàng này chỉ đếm forward mô hình; tiền xử lý chạy ngoài counter.

Latency là wall time tuần tự, đồng bộ CUDA quanh các khối GPU; end-to-end tính
từ khi đọc ảnh/chuyển RGB đến khi có câu caption, bao gồm tiền xử lý từng encoder,
truyền dữ liệu và overhead đo. BLIP ITM tính cả phần đọc/chuẩn bị ảnh riêng trong
`blip_itm`. Không bao gồm load model/index, ghi JSON hoặc chấm metrics.
Đây là phép đo batch size 1 có instrumentation,
không phải throughput của inference nhiều GPU. FLOPs dùng quy ước tại
[`FLOPS_COUNTING.md`](FLOPS_COUNTING.md); kiểm tra operators chưa được xử lý trước khi báo cáo.

## 10. Semantic Cue Fusion với memory bổ sung cho decoder

Hai pipeline mới giữ bước fusion của Semantic Cue Fusion và ghép thêm một nguồn memory
để decoder truy cập trực tiếp. Ký hiệu:

```text
V = Linear -> LayerNorm(patch ảnh)
F = Linear riêng -> LayerNorm(CLIP Text cues)
U = SemanticCueFusion(Q=V, K=F, Value=F)
C = TextContextEncoder(tokens của caption truy hồi)

fact_text_rag:   memory = concat(U, C)
fact_memory_rag: memory = concat(U, F)
```

`concat` nối theo chiều token, không nối chiều đặc trưng. Mọi token có chiều
`DMODEL`. Mỗi fusion block vẫn có cross-attention, residual + LayerNorm, FFN,
residual + LayerNorm như Semantic Cue Fusion hiện có. Mặc định một block và bỏ CLS;
model, engine và inference vẫn nhận cờ `include_cls_token`.

### Cue Text RAG: fusion ảnh–cues và caption memory

Mã nguồn trong `src/fact_text_rag`, script trong `script/fact_text_rag`.
Dataset lấy cues qua loader chung và caption tokens qua loader riêng của pipeline;
cả hai dùng `TEXT_RAG_CAPTION_SORT_BY` và `TOP_K_CAPTIONS`, nên lấy đúng cùng tập caption.
Cột `tokens` phải căn hàng với `captions` và ba cột cues.

Caption context dùng cùng cách tokenize theo vocabulary, phân cách bằng `<eos>`,
cắt/padding tới `MAX_CTX_LENGTH` như Text RAG. Context encoder dùng
`CTX_NLAYERS`, positional encoding và chia sẻ token embedding với decoder.
Nhánh này được train và không cache đầu ra context encoder.

Đặt trong `.env`, ví dụ:

```dotenv
RUN_MODE=fact_text_rag_itm_sort
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
CTX_NLAYERS=2
```

`MAX_CTX_LENGTH` giữ cách tính mặc định từ top K và `CTX_TOKENS_PER_CAPTION`,
hoặc có thể đặt tường minh như Text RAG.

```bash
accelerate launch script/fact_text_rag/train.py
accelerate launch script/fact_text_rag/generate_captions.py
python script/shared/evaluate.py
```

### Cue Memory RAG: fusion ảnh–cues và cue memory

Mã nguồn trong `src/fact_memory_rag`, script trong `script/fact_memory_rag`.
Pipeline này không có caption context encoder. `F` được tính một lần và dùng
chung cho K/V trong fusion và phần memory ghép thêm. Không encode CLIP lần hai,
không thêm projector thứ hai và không detach `F`: gradient từ cả hai đường
đều cập nhật cue projector.

Số cues linh hoạt theo ảnh. Encoder padding theo số cues lớn nhất của batch;
memory có chiều `[batch, số patches + số cue slots, DMODEL]`. Decoder nhận mask
`concat(mask patches toàn False, mask cue padding)` trong cả teacher forcing
và beam search. Với Cue Text RAG, phần mask bổ sung lấy từ caption context.
Các vị trí padding không tham gia decoder cross-attention.

Đổi sang một `RUN_MODE` khác trong `.env`, ví dụ:

```dotenv
RUN_MODE=fact_memory_rag_itm_sort
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

```bash
accelerate launch script/fact_memory_rag/train.py
accelerate launch script/fact_memory_rag/generate_captions.py
python script/shared/evaluate.py
```

Cả hai dùng `VISUAL_ENCODER_MODEL` cho CLIP Text đóng băng, projected embedding
gốc không L2 normalize, loại trùng chuỗi trước encode và cache lười FP32 trong
RAM CPU riêng từng process như Semantic Cue Fusion. Không thêm ngưỡng hay giới hạn cues.
Fusion không có cues dùng patch ảnh sau visual projector; Cue Text RAG vẫn báo lỗi
nếu context caption rỗng.
Generate tính memory một lần mỗi batch và truyền cả memory lẫn padding mask
vào beam search. Dataset/collate vẫn trả tuple.

Trong phần bổ sung này, `src/shared` chỉ giữ ba thành phần lõi dùng cho các
pipeline cues: `src/shared/cues/dataset.py`, `src/shared/cues/encoder.py` và `src/shared/cues/fusion.py`.
Mỗi pipeline có engine, inference, decoder và script train/generate riêng.
Cue Text RAG cũng có caption context encoder và hàm encode caption tokens riêng;
Text RAG giữ các thành phần của nó trong `src/text_rag`.
Engine và inference unpack tuple tường minh theo từng pipeline, không suy đoán
loại batch bằng số phần tử. Script khởi tạo trực tiếp dataset và model, không
qua runner dùng chung hay cờ chọn loại caption context.

Tên tham số checkpoint và hành vi mô hình được giữ nguyên khi tổ chức lại mã.
Các pipeline mới cần checkpoint riêng theo `RUN_MODE`; `RUN_MODE` chỉ đặt tên
thí nghiệm, script quyết định kiến trúc. Khi generate phải dùng đúng script,
sort, top K và cấu hình train.

Kiểm tra tự động dùng dữ liệu nhỏ và CLIP Text nhỏ khởi tạo tại chỗ, không tải
model: mỗi pipeline một batch train/validation/generate, `num_workers=0`.
Tests kiểm tra cùng nguồn caption/cues, padding mask, gradient, tái sử dụng F,
cache train–validation và cache mới khi generate, cùng CUDA FP16 nếu có GPU.

### Cue Token RAG: fusion ảnh–cues và memory token của attributes/triplets

Mã nguồn trong `src/fact_token_rag`, scripts trong `script/fact_token_rag`.
Pipeline kế thừa `SemanticCueFusionCaptioner` để dùng trực tiếp fusion và decoder của Semantic Cue Fusion.
Dataset fusion, CLIP encoder/cache và collation đầu vào fusion dùng các thành phần
Semantic Cue Fusion hiện có; không phụ thuộc `fact_text_rag`. Vòng train/validation nằm riêng
trong `fact_token_rag.engine_rag` để đọc batch có thêm token cues.
Không chỉnh sửa mã nguồn `fact_rag` để phục vụ pipeline mới.

```text
U = fusion patch ảnh với CLIP cues, giống Semantic Cue Fusion
T = shared decoder embedding -> positional encoding -> Transformer encoder
    của token lấy từ attribute_texts và triplet_texts
memory = concat(U, T)
```

Cả hai nhánh chọn cùng top K captions theo `TEXT_RAG_CAPTION_SORT_BY`.
Fusion vẫn lấy cả ba loại cues; nhánh token chỉ dùng attributes và triplets,
theo thứ tự caption rồi attributes trước triplets. Caption gốc và cột `tokens`
không làm nội dung memory bổ sung. Dùng contexts **chưa chuẩn hoá aliases**.

Tokenizer đưa về chữ thường để khớp vocabulary decoder, thay `-` bằng khoảng trắng,
xoá `'` rồi tách whitespace: `man's t-shirt` thành `mans`, `t`, `shirt`.
Quy tắc này chỉ áp dụng cho nhánh token; chuỗi cues đưa qua CLIP giữ nguyên.
Cues được loại trùng bằng chuỗi gốc sau trim/gộp whitespace. Cues đã giữ lại
không lặp ở các caption sau. Nhánh token train cùng decoder, không cache hidden states.

`CUE_CTX_TOKENS_PER_CAPTION` là giới hạn **tổng token cues của từng caption**,
bao gồm `<eos>` ở cuối mỗi cue. Chỉ thêm cue nguyên vẹn; nếu cue tiếp theo không
vừa ngân sách caption thì dừng caption đó, tiếp tục sang caption kế tiếp.
Không cắt giữa triplet. Tổng chiều dài được tính riêng với caption context cũ:

```text
MAX_CUE_CTX_LENGTH = TOP_K_CAPTIONS * CUE_CTX_TOKENS_PER_CAPTION
```

Dataset padding tới giới hạn này và trả mask. Nhánh bổ sung rỗng thì mẫu đó chỉ
dùng `U`; model không đưa hàng all-padding qua token encoder. Batch có cả mẫu
có/rỗng sẽ mask toàn bộ phần `T` của mẫu rỗng. Nếu cả batch rỗng thì memory chỉ có `U`.
Nhánh fusion không có cues dùng patch ảnh sau visual projector. Train Accelerate bật
`find_unused_parameters=True` vì token encoder có thể không được dùng ở một GPU.

Ví dụ `.env`:

```dotenv
RUN_MODE=fact_token_itm_sort
RAG_CONTEXTS_SUBDIR=rag_contexts
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_CTX_TOKENS_PER_CAPTION=32
CTX_NLAYERS=2
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

Với cấu hình ví dụ, nhánh bổ sung tối đa 128 token, độc lập `MAX_CTX_LENGTH`.
CLIP Text đóng băng/cache CPU, bỏ CLS, optimizer/scheduler, chuẩn hoá loss theo
token thật, checkpoint và trường `cocoid` trong predictions theo cơ chế hiện có.
Chọn `RUN_MODE` riêng và giữ nguyên budget/top K khi generate.

```bash
accelerate launch script/fact_token_rag/train.py
accelerate launch script/fact_token_rag/generate_captions.py
python script/shared/evaluate.py
```

### Cue Attribute RAG: fusion ảnh–cues và memory token của attributes

Pipeline này giữ fusion giống Cue Token RAG: ảnh fusion với cả `object_texts`,
`attribute_texts` và `triplet_texts`. Memory bổ sung chỉ dùng token từ
`attribute_texts`; các caption được sort và chọn top K theo cùng cấu hình.

Pipeline dùng lại model, tokenizer, quy tắc padding, train/validation và inference
của Cue Token RAG. Khi ảnh không có attributes, decoder chỉ dùng fused memory.
Thanh tiến trình dùng nhãn `Cue Token RAG` của engine được tái sử dụng.
Đặt `RUN_MODE` riêng để tạo checkpoint và kết quả riêng:

```dotenv
RUN_MODE=fact_attribute_itm_sort
RAG_CONTEXTS_SUBDIR=rag_contexts
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_CTX_TOKENS_PER_CAPTION=32
```

```bash
accelerate launch script/fact_attribute_rag/train.py
accelerate launch script/fact_attribute_rag/generate_captions.py
python script/shared/evaluate.py
```

### Cue Fusion Cue Bias: fusion ảnh–cues và bias logits theo cue

Mã nguồn trong `src/fact_fusion_fact_bias`, scripts trong
`script/fact_fusion_fact_bias`. Pipeline dùng nguyên dataset, CLIP encoder/cache
và fusion hiện có. Chọn captions bằng `TEXT_RAG_CAPTION_SORT_BY` và
`TOP_K_CAPTIONS`, rồi lấy đủ objects, attributes, triplets. Dùng context chưa
chuẩn hóa aliases. Decoder chỉ nhận fused memory, không concatenate memory bổ sung.

Ở mỗi timestep, dùng hidden state cuối decoder và vector cue sau projector:

```text
gate(t, j) = sigmoid(MLP([h_t; F_j]))
bias(t, w) = max gate(t, j) của các cues chứa token ID w; ngoài cues bằng 0
alpha = softplus(raw_alpha), khởi tạo alpha = 0.1
adjusted_logits = vocabulary_projection(h_t) + alpha * bias
```

MLP là `Linear(2D, D) → ReLU → Linear(D, 1) → Sigmoid`, dùng chung cho mọi
cue/timestep. `F` được tái sử dụng trực tiếp từ fusion. Gate và alpha train
bằng caption cross-entropy trên adjusted logits; bias cũng được áp dụng trước
`log_softmax` khi beam search. Giá trị alpha được in sau mỗi epoch và lưu trong
checkpoint cùng gate. Không cần thêm biến config cho kiến trúc bias mặc định này.

Model trong `src/fact_fusion_fact_bias/model.py` cung cấp `encode_memory()` trả
fused memory, projected cues và cue padding mask. `forward()` và inference
cùng dùng hàm này; generate tính một lần mỗi batch rồi tái sử dụng khi beam search.

Tokenize cho ánh xạ bias tách biệt với CLIP: chữ thường, thay `-` bằng khoảng
trắng, xóa `'`/`’`, tách dấu câu, giữ từ có trong vocabulary decoder và loại
mọi special token/OOV. Dedup token IDs trong mỗi cue; không thêm SOS/EOS,
không áp dụng ngân sách concatenate tokens. Toàn bộ token bị lọc thì bias ảnh
đó bằng 0; không có fusion cue vẫn báo lỗi như Semantic Cue Fusion.

Chọn `RUN_MODE` riêng trong `.env` trước khi chạy để tách checkpoint và kết quả
khỏi các pipeline cũ. Ví dụ:

```dotenv
RUN_MODE=fact_fusion_fact_bias_itm
SEED=42
RAG_CONTEXTS_SUBDIR=rag_contexts
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

```bash
accelerate launch script/fact_fusion_fact_bias/train.py
accelerate launch script/fact_fusion_fact_bias/generate_captions.py
python script/shared/evaluate.py
```

Giữ cùng vocabulary, CLIP model, sort, top-k và kiến trúc giữa train/generate.
Scripts dùng seed, optimizer/scheduler, chuẩn hóa loss, checkpoint và JSON
predictions có `imgid`, `cocoid`, `caption` theo cơ chế hiện có. Cờ
`include_cls_token` được giữ ở model/engine/inference, scripts mặc định bỏ CLS.
Thiết kế đầy đủ của hai biến thể bias được ghi trong
`docs/CUE_LOGIT_BIAS_PLAN.md`.

### Cue Fusion Token Bias: fusion ảnh–cues và bias logits theo token

Mã nguồn trong `src/fact_fusion_token_bias`, scripts trong
`script/fact_fusion_token_bias`. Dùng nguyên nguồn cues, sort CLIP/ITM, top-k,
CLIP Text đóng băng/cache CPU và fusion như Semantic Cue Fusion/Cue Fusion Cue Bias.
Lấy đủ `object_texts`, `attribute_texts`, `triplet_texts`; không dùng aliases
cho thí nghiệm này. Decoder chỉ nhận fused memory, không concatenate memory bổ sung.

Nhánh bias tokenize cùng quy tắc đã chốt, gom tất cả token IDs hợp lệ rồi
dedup trên toàn bộ cues của từng ảnh, giữ lần xuất hiện đầu. Không thêm
SOS/EOS, không giới hạn token budget và không giữ token OOV/special.

```text
E(w) = decoder.embedding(w), trước positional encoding và sqrt(d_model)
gate(t, w) = sigmoid(MLP([h_t; E(w)]))
bias(t, w) = gate(t, w) nếu w là ứng viên; ngoài tập ứng viên bằng 0
alpha = softplus(raw_alpha), mặc định khởi tạo 0.1
adjusted_logits = vocabulary_projection(h_t) + alpha * bias
```

MLP và alpha học cùng captioner bằng cross-entropy trên adjusted logits.
Embedding dùng chung với đầu vào decoder, không có bảng embedding riêng và
không cache vector embedding đang train. CLIP vẫn chạy để phục vụ nhánh fusion.
Mẫu không có token hợp lệ sau lọc vocabulary dùng bias 0; không có cue cho
fusion vẫn báo lỗi. Mask padding và causal mask đều dùng boolean.

`model.py` cung cấp `encode_memory()` trả fused memory như Semantic Cue Fusion.
Generate tính memory và candidate IDs/mask một lần mỗi batch, rồi dùng
`_TokenBiasBeamDecoder` với beam search chung. Bias được cộng trước
`log_softmax`; chỉ tính gate/logits cho timestep cuối khi sinh caption.

Đặt `RUN_MODE` riêng trong `.env`, ví dụ:

```dotenv
RUN_MODE=fact_fusion_token_bias_itm
SEED=42
RAG_CONTEXTS_SUBDIR=rag_contexts
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

```bash
accelerate launch script/fact_fusion_token_bias/train.py
accelerate launch script/fact_fusion_token_bias/generate_captions.py
python script/shared/evaluate.py
```

Các cấu hình vocabulary, CLIP model, sort/top-k, seed và kiến trúc cần thống nhất
giữa train/generate. Không cần thêm biến env cho alpha mặc định; muốn đổi giá trị
khởi tạo có thể truyền `initial_alpha` khi tạo model. Epoch checkpoint và alpha
được in khi generate; predictions lưu `imgid`, `cocoid`, `caption` như các pipeline khác.

### Cue Fusion Dual Attention: hai memories và gate trong decoder

Mã nguồn trong `src/fact_fusion_dual_attention`, scripts trong
`script/fact_fusion_dual_attention`. Train captioner từ đầu với nhánh fusion
giống Cue: dùng đủ objects/attributes/triplets, sort CLIP/ITM rồi lấy top-k,
CLIP Text đóng băng theo `VISUAL_ENCODER_MODEL` và cache lười RAM CPU mỗi process.

Nhánh bổ sung chọn attribute/triplet vectors từ vector CLIP trước cue projector,
qua một residual FFN adapter `LayerNorm(C) → Linear(C, 4D) → ReLU → Dropout →
Linear(4D, D) → Dropout → cộng residual`, với `C` là chiều CLIP và `D` là d_model.
Residual dùng Identity khi `C == D`, Linear(C, D) khi khác chiều.
Adapter tính một lần trước decoder.
Không tokenize cues theo vocabulary decoder, không dùng token context budget.

Mỗi decoder layer có hai cross-attention chạy song song với cùng query sau
masked self-attention và Add & Norm. Một nhánh đọc fused visual memory, nhánh
còn lại đọc cue memory sau adapter. Hai contexts được LayerNorm riêng để tính
gate; phép trộn vẫn dùng contexts gốc:

```text
G = sigmoid(MLP([H; LayerNorm_img(C_img); LayerNorm_fact(C_fact)]))
C = (1 - G) * C_img + G * C_fact
```

Gate `[B,T,1]` riêng cho từng layer, khởi tạo bằng `0.1` rồi học cùng captioner
qua caption cross-entropy. Mẫu thiếu attributes/triplets chỉ dùng nhánh ảnh;
thiếu toàn bộ cues fusion vẫn báo lỗi. Script train bật DDP unused-parameter
detection vì có batch bỏ qua nhánh cue trực tiếp. Generate tính hai memories
một lần mỗi batch và dùng lại trong beam search; predictions có cocoid và in
epoch checkpoint đã load.

Ví dụ `.env` (các cấu hình khác giữ cùng run Cue làm mốc):

```dotenv
RUN_MODE=fact_fusion_dual_attention_itm_42
SEED=42
RAG_CONTEXTS_SUBDIR=rag_contexts
TEXT_RAG_CAPTION_SORT_BY=itm
TOP_K_CAPTIONS=4
CUE_FUSION_NLAYERS=1
CUE_TEXT_BATCH_SIZE=128
```

```bash
accelerate launch script/fact_fusion_dual_attention/train.py
accelerate launch script/fact_fusion_dual_attention/generate_captions.py
python script/shared/evaluate.py
```

Dùng RUN_MODE riêng cho pipeline và từng seed để không nạp nhầm checkpoint.
`initial_gate=0.1` là mặc định constructor, không cần thêm env cho gate.
Thiết kế và checklist: [CUE_FUSION_DUAL_ATTENTION_PLAN.md](CUE_FUSION_DUAL_ATTENTION_PLAN.md).

### Cue Fusion Dual Attention Residual

Bản sao pipeline Dual Attention hiện tại, gồm adapter nhận vectors CLIP trước
cue projector. Khác biệt duy nhất về tính toán là công thức trộn trong decoder:

```text
C = C_img + G * C_fact
```

Gate vẫn khởi tạo bằng `0.1`. Đặt `RUN_MODE` mới trong `.env`, ví dụ
`fact_fusion_dual_attention_residual_itm_43`, và đặt `SEED=43` cho lần chạy đó.
Các cấu hình còn lại dùng như Dual Attention. Chạy:

```bash
accelerate launch script/fact_fusion_dual_attention_residual/train.py
accelerate launch script/fact_fusion_dual_attention_residual/generate_captions.py
python script/shared/evaluate.py
```

### Semantic Cue Fusion Prefix: cues làm prefix trong decoder

Nhánh fusion giống Semantic Cue Fusion. Attributes/triplets từ cùng top-k captions tạo
prefix `fact₁ <sep> fact₂ ... <sos>`, dùng chung embedding decoder với caption.
Prefix attention hai chiều; caption causal attention và đọc toàn bộ prefix.
Cross-attention tiếp tục đọc fused memory. Loss chỉ tính target caption và EOS.

`CUE_PREFIX_TOKENS_PER_CAPTION=30` mặc định; giới hạn prefix bằng
`TOP_K_CAPTIONS * CUE_PREFIX_TOKENS_PER_CAPTION + 1`, gồm SEP và SOS.
Nối prefix thật với caption rồi padding cuối batch, không padding riêng đến giới hạn.

Đặt RUN_MODE mới, ví dụ `semantic_cue_fusion_prefix_itm_42`, và dùng cùng cấu hình khi generate:

```bash
python script/semantic_cue_fusion_prefix/build_vocab.py --vocab-path artifacts/vocab_v3.json --output-path artifacts/vocab_prefix.json
```

Sau đó đặt `VOCAB_PATH=artifacts/vocab_prefix.json` trong `.env` rồi chạy:

```bash
accelerate launch script/semantic_cue_fusion_prefix/train.py
accelerate launch script/semantic_cue_fusion_prefix/generate_captions.py
python script/shared/evaluate.py
```

Script tạo vocab giữ IDs cũ và thêm SEP; `--output-path` bắt buộc chỉ file đầu ra riêng.
Train/generate đọc file từ `VOCAB_PATH` và báo lỗi nếu thiếu hoặc không có SEP. Beam search riêng không tính cues
vào score/length penalty và không sinh SEP trong caption.
Chi tiết: [CUE_FUSION_PREFIX_PLAN.md](CUE_FUSION_PREFIX_PLAN.md).

### Semantic Cue Fusion Prefix Segment: thêm segment embedding

Pipeline `semantic_cue_fusion_prefix_segment` là bản sao độc lập của Prefix, bổ sung
`Embedding(2, d_model)` có thể học, cả hai vector khởi tạo bằng 0:

- Segment 0: các cue và `<sep>`.
- Segment 1: từ `<sos>` trở đi, gồm caption.

Đầu vào decoder là word embedding đã scale + positional encoding + segment embedding.
Giữ nguyên vị trí liên tục, fusion, retrieval, loss và beam search của Prefix.
Ranh giới segment caption là `prefix_lengths - 1`; mask attention vẫn dùng
`prefix_lengths`, nên `<sos>` vẫn đọc hai chiều toàn bộ prefix như bản cũ.

Dùng lại `vocab_prefix.json` qua `VOCAB_PATH`, không thêm special token hoặc biến
config mới. Đặt `RUN_MODE` riêng, ví dụ `semantic_cue_fusion_prefix_segment_42`, rồi train từ đầu:

```bash
accelerate launch script/semantic_cue_fusion_prefix_segment/train_save_epochs.py
accelerate launch script/semantic_cue_fusion_prefix_segment/select_checkpoint.py
accelerate launch script/semantic_cue_fusion_prefix_segment/generate_captions.py
python script/shared/evaluate.py
```

`train.py` trong cùng thư mục vẫn hỗ trợ chọn checkpoint bằng val loss.
Không nạp trực tiếp checkpoint Prefix cũ vào pipeline mới vì có thêm trọng số segment.

### Chọn checkpoint bằng validation CIDEr sau khi train

Baseline, Semantic Cue Fusion, Semantic Cue Fusion Prefix, Semantic Cue Fusion Prefix Segment và Cue Fusion Token Bias có quy trình lưu từng epoch rồi chọn checkpoint
bằng CIDEr. Đặt `RUN_MODE` riêng cho mỗi pipeline và seed, dùng cùng cấu hình khi
train, chọn checkpoint và generate test. Script train mới yêu cầu thư mục chưa có
`epoch_*.pth` để tránh trộn trọng số từ các lần chạy khác nhau.

Preprocessing tạo cả `val_caption_df.parquet` và `val_df.parquet`. Grouped validation
có một dòng cho mỗi ảnh, giữ đủ `all_raws`, `all_tokens` và `cocoid`, cùng schema với
test. Đường dẫn dùng `VAL_DF_PATH` trong config.

Với Baseline, đặt `RUN_MODE` riêng (ví dụ `baseline_cider_42`), `SEED` và `VOCAB_PATH`
phù hợp, rồi chạy:

```bash
accelerate launch script/baseline/train_save_epochs.py
accelerate launch script/baseline/select_checkpoint.py
accelerate launch script/baseline/generate_captions.py
python script/shared/evaluate.py
```

Baseline dùng nguyên model, patch features (bỏ CLS), engine và beam search hiện có;
không cần KB, retrieval contexts hoặc CLIP Text encoder. `train_save_epochs.py` ghi
`training_log.json` tại root; generate ghi `inference_log.json`, gồm tổng thời gian
sinh và thời gian trung bình mỗi ảnh từ visual features đã trích sẵn. `train.py`
cũ vẫn dùng val loss và lưu best/last như trước.

```bash
python script/shared/preprocess_mscoco.py
accelerate launch script/semantic_cue_fusion/train_save_epochs.py
accelerate launch script/semantic_cue_fusion/select_checkpoint.py
accelerate launch script/semantic_cue_fusion/generate_captions.py
python script/shared/evaluate.py
```

Với Prefix, chuẩn bị vocabulary có `<sep>` và đặt `VOCAB_PATH` như hướng dẫn ở trên.

```bash
accelerate launch script/semantic_cue_fusion_prefix/train_save_epochs.py
accelerate launch script/semantic_cue_fusion_prefix/select_checkpoint.py
accelerate launch script/semantic_cue_fusion_prefix/generate_captions.py
python script/shared/evaluate.py
```

Cue Fusion Token Bias dùng cùng quy trình, với `initial_alpha=0.3` như script
train Token Bias hiện tại. Cấu hình này được lưu trong từng checkpoint và dùng lại
khi chọn best. Log mỗi epoch có thêm giá trị alpha đã học.

```bash
accelerate launch script/fact_fusion_token_bias/train_save_epochs.py
accelerate launch script/fact_fusion_token_bias/select_checkpoint.py
accelerate launch script/fact_fusion_token_bias/generate_captions.py
python script/shared/evaluate.py
```

`train_save_epochs.py` train từ đầu, in train loss và lưu `epoch_01.pth`,
`epoch_02.pth`, ... trong `artifacts/checkpoints/seed_<SEED>/<RUN_MODE>/` theo cấu hình mặc định. Mỗi file lưu trọng số model,
epoch, train loss, cấu hình model/retrieval, vocabulary và seed. Quy trình này bỏ
validation loss, optimizer/scheduler trong checkpoint và `last_checkpoint.pth`.
Các file trọng số dùng được để khởi tạo giai đoạn fine-tune hoặc học tăng cường.

Các script `train_save_epochs.py` tự ghi `training_log.json` tại root project,
cùng cấp với `src` và `script`. Mỗi lần train mới tạo lại file log này.
File chứa seed, cấu hình model/retrieval, optimizer,
scheduler, batch size, đường dẫn dữ liệu/vocabulary, `captioner_params` (tổng tham số
captioner), `trainable_params` (tham số được huấn luyện), phiên bản môi trường
và Git commit nếu có. Sau mỗi epoch, main process cập nhật train loss, learning rate
và thời gian epoch (gồm lưu checkpoint); Token Bias ghi thêm alpha.
Trong `runtime`, `gpu_name` tự nhận diện tên GPU của main process; `num_gpus`
ghi số GPU dùng trong job CUDA/DDP với một process/GPU. Chạy CPU ghi `null` và `0`.
`total_epoch_seconds` ghi tổng `duration_seconds` của các epoch đã hoàn tất,
đơn vị giây, được cập nhật mỗi lần ghi log.
Trạng thái ban đầu là `running`, kết thúc thành công chuyển thành `completed`.
Nếu quá trình dừng, log các epoch đã hoàn tất vẫn được giữ. Không tính thêm val loss;
validation CIDEr vẫn nằm trong `checkpoint_scores.json` sau bước chọn checkpoint.

Để lưu cả console, chạy qua `tee` trên Bash/Kaggle (đường dẫn tương đối tính từ
thư mục project):

```bash
set -o pipefail
PYTHONUNBUFFERED=1 accelerate launch script/semantic_cue_fusion/train_save_epochs.py 2>&1 | tee training.log
```

Chạy lệnh trên từ root project để `training.log` cũng được tạo ngay tại root;
`tee` vừa hiển thị vừa ghi
stdout/stderr, gồm cả warnings và lỗi. Có thể thay đường dẫn sau `tee` để lưu file
ở nơi khác. Khi dùng cell Kaggle, thêm `%%bash` ở đầu cell. Thay tên thư mục script
để áp dụng cho Baseline, Prefix, Prefix Segment hoặc Token Bias. Các script `train.py` chọn
checkpoint bằng val loss giữ nguyên.

Các script `generate_captions.py` của các pipeline trên tự ghi `inference_log.json`
tại root project sau khi lưu predictions thành công. Log chứa checkpoint/epoch,
seed, số ảnh duy nhất, cấu hình generation, GPU/mixed precision,
`total_generation_seconds` và `seconds_per_image` (tổng thời gian chia số ảnh).

Phạm vi đo là hàm generate với visual features và retrieval contexts có sẵn:
gồm đọc features theo batch, chuyển dữ liệu, cache/CLIP Text encoding khi cache miss,
fusion, beam search và gather captions. Baseline chỉ đọc visual features, projection,
beam search và gather, không có retrieval context hoặc text cache.
Không gồm khởi tạo dataset/context/prefix,
tải model/checkpoint, trích đặc trưng ảnh, retrieval/reranking đã làm trước,
ghi predictions JSON hoặc chấm metrics. Cache bắt đầu rỗng ở mỗi process;
không chạy warm-up batch, nên thời gian lượt đầu vẫn được tính.

Các process/GPU đồng bộ ở đầu phép đo; cuối phép đo chờ GPU hoàn tất và lấy
thời gian lớn nhất giữa các process. Chỉ main process ghi JSON. Đây là generation
time trên đầu vào trích sẵn, không phải end-to-end latency từ ảnh thô.
`seconds_per_image` là trung bình theo batch, không phải latency chạy batch size 1.
File log được ghi đè ở lần generate tiếp theo.

Lưu console inference bằng lệnh chạy từ root project:

```bash
set -o pipefail
PYTHONUNBUFFERED=1 accelerate launch script/semantic_cue_fusion/generate_captions.py 2>&1 | tee inference.log
```

`select_checkpoint.py` sinh một caption cho mỗi ảnh validation ở từng epoch bằng
beam search hiện tại, dùng `BEAM_SIZE`, `MAX_LENGTH` và length penalty `1.0`, giống
script generate test. References được PTB-tokenize một lần, chỉ chấm CIDEr.
Cues CLIP được cache và dùng lại giữa các checkpoint trong cùng lần chạy.
Khi dùng Accelerate, captions được gather trước khi chấm trên main process.

Kết quả nằm cùng thư mục checkpoint.

- `best_checkpoint.pth` là bản sao checkpoint có validation CIDEr cao nhất,
  tương thích với `generate_captions.py` hiện có. Nếu bằng điểm, giữ epoch sớm hơn.
- Một file `checkpoint_scores.json` ghi cấu hình generation, từng epoch và CIDEr,
  epoch tốt nhất, điểm tốt nhất và đường dẫn best checkpoint. Điểm JSON giữ thang
  đo gốc như `metrics.json`, console hiển thị nhân 100.

JSON được cập nhật sau mỗi checkpoint đã chấm. Chạy lại script sẽ chấm lại toàn bộ
epoch và cập nhật cùng file JSON. Quá trình chọn checkpoint dùng grouped validation;
đánh giá test chạy sau khi đã chọn best.

`train.py` tiếp tục phục vụ quy trình chọn checkpoint theo val loss.

## 11. Bổ sung COCO ID vào predictions

Các script generate của baseline, image/text/multimodal RAG và các pipeline cues
ghi trực tiếp `imgid`, `cocoid`, `caption` vào `predictions.json`. `cocoid` lấy từ
test split; evaluator captioning hiện tại vẫn dùng `imgid`. Script dưới đây dùng
để bổ sung `cocoid` cho các file kết quả cũ.

```bash
python script/shared/add_cocoid_to_predictions.py
```

Mặc định đọc `PREDICTIONS_PATH` theo `RUN_MODE` và ánh xạ `imgid` sang `cocoid`
từ `TEST_DF_PATH`. Xuất `predictions_cocoid.json` cùng thư mục; giữ nguyên
file gốc, thứ tự, caption và các trường có sẵn. Có thể chỉ định file khác:

```bash
python script/shared/add_cocoid_to_predictions.py --predictions artifacts/results/fact_rag_itm_sort/predictions.json
```

Các tùy chọn khác: `--test-df` và `--output`. Script báo lỗi nếu thiếu ánh xạ,
ánh xạ không nhất quán hoặc `cocoid` có sẵn không khớp. Khi chấm bằng CHAIR
của OPERA, dùng file mới với `--image_id_key cocoid --caption_key caption`.

## 12. Đánh giá captioning và CHAIR trong cùng một lệnh

```bash
python script/shared/evaluate.py
```

Script dùng `INFERENCE_DF_PATH` làm captions tham chiếu (mặc định `TEST_DF_PATH`), đọc predictions theo `RUN_MODE`, chạy CHAIR trong
`third_party/opera/chair.py` trước, rồi tính BLEU, METEOR, ROUGE-L, CIDEr và SPICE.
Chạy tuần tự để giảm mức RAM sử dụng cùng lúc. Chỉ ghép và ghi `metrics.json`
khi cả hai phần thành công; nếu CHAIR lỗi thì dừng trước bước tính metric captioning.
CHAIR dùng `cocoid`; các metric captioning tiếp tục dùng `imgid`.
Khi chấm CHAIR, file predictions phải có `cocoid` trong từng dòng; dùng script ở mục 11
cho các kết quả cũ chưa có trường này. Sau khi giữ bản sao file gốc, đổi tên
`predictions_cocoid.json` thành `predictions.json` trong thư mục kết quả tương ứng
để `evaluate.py` đọc được.

Để chấm Flickr30k hoặc bộ captions tham chiếu khác mà không chạy CHAIR:

```dotenv
INFERENCE_DF_PATH=/kaggle/working/artifacts/splits/flickr30k_test_df.parquet
```

```bash
python script/shared/evaluate.py --skip-chair
```

- `INFERENCE_DF_PATH`: đường dẫn file Parquet tham chiếu trong config/env, mặc định `TEST_DF_PATH`.
  File cần có `imgid` và `all_raws` (danh sách captions tham chiếu), IDs khớp với predictions.
- `--skip-chair`: không chạy CHAIR, không đọc/ghi cache hay `chair_details.json`,
  và không thêm `CHAIRs`/`CHAIRi` vào `metrics.json`. Predictions chỉ cần `imgid`, `caption`.

Đường dẫn predictions và metrics đầu ra vẫn theo cấu hình hiện tại (`RUN_MODE`/`RESULT_DIR`).
Các bước chuẩn bị annotations COCO và dữ liệu NLTK cho CHAIR bên dưới chỉ cần khi chấm CHAIR.

Chuẩn bị `captions_train2014.json`, `captions_val2014.json`,
`instances_train2014.json`, `instances_val2014.json` trong `COCO_ANNOTATIONS_DIR`.
Mặc định thư mục này nằm cạnh `dataset_coco.json`; có thể ghi đè trong `.env`:

```dotenv
COCO_ANNOTATIONS_DIR=D:/workspace/ML/dataset/mscoco/annotations
```

Cài tài nguyên xử lý tiếng Anh một lần trong môi trường chạy:

```bash
python -m pip install nltk tqdm
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet
```

Kết quả lưu trong `artifacts/results/<RUN_MODE>/`:

- `metrics.json`: các metric hiện có, thêm `CHAIRs`, `CHAIRi`, `SPICE_Object_Macro_F1`,
  `SPICE_Attribute_Macro_F1` và `SPICE_Relation_Macro_F1`.
- `chair_details.json`: đầu ra evaluator OPERA, gồm điểm tổng, Recall,
  danh sách đối tượng và đối tượng hallucinate của từng caption.

Ba điểm F1 thành phần được lấy từ chính lượt chạy SPICE, không chạy parser thêm lần nữa.
Mỗi điểm là trung bình F1 trên các ảnh có giá trị hữu hạn ở nhóm tương ứng; bỏ qua
giá trị `NaN` mà SPICE trả về khi không có tuple để chấm. Nếu toàn bộ nhóm không có
điểm hợp lệ, JSON lưu `null` và console/notebook hiển thị `N/A`. Điểm JSON giữ
thang 0–1; khi hiển thị được nhân 100 như SPICE tổng.

CHAIRs/CHAIRi càng thấp càng tốt. JSON lưu tỷ lệ gốc; console hiển thị ×100
như các metric hiện có. Evaluator giữ nguyên cách tính của file OPERA đã tải.
Nguồn: https://github.com/shikiw/OPERA/blob/main/chair.py

`evaluate.py` gọi trực tiếp CLI `chair.py`; dùng cơ chế cache sẵn có của OPERA
tại `artifacts/chair/opera_cli.pkl`. Xoá cache nếu đổi annotations hoặc evaluator.
Không cần train hoặc generate lại nếu predictions đã có `cocoid`.
