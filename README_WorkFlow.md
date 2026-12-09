# Gemma 2 SFT and the Pipeline 1 benchmark

## In English

Choose Gemma 2 in the shared SFT notebook to follow this example. Set `MODEL_NAME = "unsloth/gemma-2-9b-it-bnb-4bit"` in **Setup**. The notebook teaches Gemma to write quadcopter reward code and then checks its replies to new prompts. A reward function is Python code that takes information about the quadcopter, such as its distance from the target, and returns a score. [SFT notebook](notebooks/reward_acceptance_rate_sft.ipynb)

### Fine-tune Gemma

1. **Setup and Model & Trainer Setup.** The notebook selects Gemma 2 9B from Unsloth, loads the pretrained model and its tokenizer, and attaches a LoRA adapter. The adapter is a small set of extra weights that can be trained with much less GPU memory than updating the full model.
2. **Data Prep.** The notebook loads 7,095 examples from Avishkar. Each contains a user request and a reference Python answer. It shuffles them and splits them into 5,676 for training, 709 for validation during training, and 710 set aside for a separate test. The tokenizer turns the text into tokens Gemma can process.
3. **Training.** Gemma practices predicting the next token in the training examples. Training loss measures its prediction errors on those examples, and the trainer uses those errors to update the LoRA weights. Validation loss measures prediction errors on the held-aside validation examples. The notebook periodically saves the learned adapter weights in a checkpoint.

**Output.** A saved LoRA adapter you can load again with Gemma.

### Generate and benchmark under Inference Test

1. **Load the trained adapter.** The notebook selects the latest saved adapter checkpoint in `outputs_dir` so Gemma can use the adjustments learned during fine-tuning.
2. **Generate fresh answers.** The cell under **Benchmark** takes prompts from a separate list of 1,000 prompts. Set `NUM_CANDIDATES = 5` for a quick test with the first five. Gemma receives one prompt at a time and writes a new Python reply for each. [Benchmark prompts](data/test_prompts.py)
3. **Check the answers in the same benchmark run.** Pipeline 1 extracts the Python, checks syntax and allowed operations, applies the variable-name diversity rule, and runs the function on mock data. Each function should return one finite score per quadcopter. The notebook saves the prompt, reply, and reason it passed or failed.

**Output.** Generated Python files, validation logs, and an acceptance rate. In the saved five-prompt run using `checkpoint-30`, four passed and one failed the runtime check, for **80% acceptance**. Pipeline 2 measures whether those rewards help a controller learn to fly in simulation.

## Tiếng Việt -because I need to double-check my understanding

Notebook Gemma có hai nhiệm vụ. Đầu tiên, huấn luyện Gemma viết hàm thưởng cho quadcopter. Sau đó, đưa cho Gemma các câu hỏi mới và kiểm tra mã nó viết. Hàm thưởng là hàm Python nhận thông tin như vị trí, vận tốc hoặc khoảng cách tới đích, rồi trả về một điểm số cho mỗi quadcopter.

### Fine-tuning

1. **Setup và Model & Trainer Setup.** Notebook chọn Gemma 2 9B từ Unsloth, nạp mô hình đã được huấn luyện sẵn và tokenizer, rồi gắn LoRA adapter. Adapter chứa một nhóm nhỏ các trọng số có thể cập nhật. Huấn luyện nhóm trọng số này cần ít bộ nhớ GPU hơn so với cập nhật toàn bộ mô hình.
2. **Data Prep — Chuẩn bị dữ liệu.** Notebook đọc 7.095 ví dụ của Avishkar. Mỗi ví dụ gồm một câu hỏi và một câu trả lời mẫu bằng Python. Notebook xáo trộn rồi chia thành 5.676 ví dụ huấn luyện, 709 ví dụ đánh giá trong lúc huấn luyện, và 710 ví dụ dành cho một lần kiểm tra riêng. Tokenizer chuyển văn bản thành các đơn vị nhỏ gọi là token để Gemma xử lý.
3. **Training — Huấn luyện và lưu checkpoint.** Gemma tập dự đoán token tiếp theo trong các ví dụ huấn luyện. Training loss đo mức độ sai lệch của các dự đoán trên tập huấn luyện. Trainer dùng sai lệch đó để cập nhật trọng số LoRA. Validation loss đo sai lệch trên 709 ví dụ được giữ riêng để đánh giá. Theo định kỳ, notebook lưu các trọng số LoRA đã học vào một checkpoint.

**Đầu ra** là LoRA adapter đã huấn luyện, được lưu trong checkpoint để dùng lại với Gemma.

### Inference Test — Sinh câu trả lời và chạy benchmark

1. **Nạp checkpoint.** Notebook chọn checkpoint adapter mới nhất đã lưu trong `outputs_dir`, rồi chuẩn bị Gemma cùng adapter để sinh câu trả lời.
2. **Đưa câu hỏi mới cho Gemma.** Cell trong mục **Benchmark** lấy câu hỏi từ bộ 1.000 câu hỏi riêng. Đặt `NUM_CANDIDATES = 5` để chạy thử với năm câu đầu tiên. Gemma nhận từng câu hỏi và tự viết một hàm thưởng Python. [Câu hỏi benchmark](data/test_prompts.py)
3. **Kiểm tra câu trả lời ngay trong cùng lần chạy.** Pipeline 1 tách mã Python khỏi câu trả lời, kiểm tra cú pháp và các thao tác được phép, kiểm tra độ đa dạng dựa trên tên biến, rồi chạy thử hàm bằng dữ liệu quadcopter giả lập. Hàm cần trả về một điểm hữu hạn cho mỗi quadcopter. Notebook lưu câu hỏi, câu trả lời và lý do mỗi ứng viên vượt qua hay bị loại.

**Đầu ra** là các tệp Python, log kiểm tra và tỷ lệ chấp nhận. Trong lần chạy đã lưu với `checkpoint-30`, 4 trong 5 câu trả lời vượt qua các bước kiểm tra, đạt **80%**. Câu còn lại gặp lỗi ở bước chạy thử. Để biết các hàm thưởng đó có giúp bộ điều khiển học cách bay đến đích hay không, dự án đo kết quả bay trong mô phỏng ở Pipeline 2.
