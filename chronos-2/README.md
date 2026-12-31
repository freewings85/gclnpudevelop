# JS_windpower

## 一、服务接口
1. `POST /shanxi/sx-rlprice-v2/health`
2. `POST /shanxi/sx-rlprice-v2/inference`
3. `POST /shanxi/sx-rlprice-v2/finetune`


## 二、请求结构
```json
```

### 1.字段说明：
    ossSysHis: str  数据路径  必传
    ossWeaHis: str   数据路径  必传
    ossSysFut: str   数据路径  必传
    ossWeaFut: str   数据路径  必传
    preDate: str     预测日期：20260810   必传
    modelVersion: Optional[str] = None  版本号，不传模型选product最新，传的话选相关版本例如 20260819  非必传

### 2.CSV 格式说明
`ossPath`（数据）建议使用 UTF-8 编码的 `csv`，首行为表头。


## 三、返回结构
```json
```

### 1.字段说明：
    code: 0,    标志位
    msg: msg,   返回信息
    data: "",   返回结果
    modelVersion: 20260601,  版本号
    modelName:    sx-rlprice-v2   模型名


失败时 `code=0`、`status=false`，`msg` 为错误原因。`data`={}
成功时 `code=1`、`status=success`、`msg=success`,`data` 为[{ "ts": "2025-11-30 01:00:00", "pre_value": 125.24}, {"ts": "2025-11-30 01:15:00","pre_value": 125.61}],


## 四、代码说明
main.py： 主函数
model_service.py：推理主函数  微调主函数 数据处理，模型加载
selfconfig.py：项目所需配置
weather_aggregate.py：求取多个地市气象加权均值，可在selfconfig.py文件中配置地市权重
README.md 
requirements.bx

## 五、模型存储
  mlflow 模型存储规则： 
  实验=registered_model_name= 当前代码的项目名，方便后续代码对应实验
  runname=alias= 时间，  运行时间=模型版本名 方便后续根据模型找对应运行的实验和对应的模型版本

## 五、运行与调用示例
### 推理：
```txt
  curl -X POST "http://127.0.0.1:8090/jiangsu/js-dart-diff/inference" \
    -H "Content-Type: application/json" \
    -d '{
      "freq": 15,
      "time": "time",
      "seqLen": 30,
      "preDate": "20260630",
      "predLen": 1,
      "ossPath": "test/jiangsu_da_rt_diff/test_20260630.csv",
      "alias":"20260601_v1"
  }'
```



### 微调
```txt
  curl -X POST "http://127.0.0.1:8090/jiangsu/js-dart-diff/finetune" \
    -H "Content-Type: application/json" \
    -d '{
      "freq": 15,
      "time": "time",
      "seqLen": 30,
      "preDate": "20260601",
      "predLen": 1,
      "ossPath": "test/jiangsu_da_rt_diff/test.csv"
  }'

curl -X POST "http://127.0.0.1:8090/jiangsu/js-dart-diff/finetune" \
    -H "Content-Type: application/json" \
    -d '
  {
  "ossPath": "sm-model-retrain/modelRetrain/history/JS_DART_DIFF_train_history.csv"
}'
```

## 六、本地微调/推理测试入口与数据目录

五个入口脚本均通过 `local_test.py` 读取公共配置（目标列 `day_ahead_clearing_price`、频率 15 分钟、上下文 `seqLen=1344`（14 天）、预测长度 `predLen=672`（7 天）），设备与基础模型路径在 GPU/NPU 上自动适配（`model_service.get_runtime_device()` 优先 `npu:0`，其次 `cuda`，最后 `cpu`；`local_test.baseChronosPath` 依次探测 `CHRONOS_BASE_MODEL_PATH`、`/data/hw-xyf/model/chronos-2`、`/mnt/model/chronos-2`）。

### A800 与 950DT 单卡对比

两台机器检出同一 Git 提交，在各自的容器内只暴露一张目标卡。在 `chronos-2/` 目录运行对应命令。基模位于仓库外，程序对 `config.json` 和 `model.safetensors` 校验 SHA-256。请为两端挂载同一份基模，基模和全参微调的 `dropout_rate` 均为 0.1，LoRA 另设 `lora_dropout=0.2`。

```bash
# A800
CHRONOS_BASE_MODEL_PATH=/data/hw-xyf/model/chronos-2 python3 -u run_benchmark.py --device a800

# 950DT
CHRONOS_BASE_MODEL_PATH=/mnt/model/chronos-2 python3 -u run_benchmark.py --device 950dt
```

- 对比环境使用 Python 3.12、PyTorch 2.10.0、chronos-forecasting 3.0.0、transformers 5.12.1、peft 0.19.1、accelerate 1.16.0、NumPy 2.1.3 和 pandas 2.3.3。GPU 使用 CUDA 12.8 版 PyTorch，NPU 使用 torch_npu 2.10.0.post7。旧版 `requirements.txt` 与此环境有差异。
- 默认依次评估基模、从基模做 LoRA 微调并评估、从基模做全参微调并评估。可用 `--mode base` 仅跑基模，或用 `--mode lora`、`--mode full` 在基模评估之后只跑一种微调。推理读取 `save_model/` 下本次新增的模型目录。
- `selfconfig.RANDOM_SEED = 42` 控制 Python、NumPy、PyTorch、CUDA / NPU、Trainer 的 `seed` 与 `data_seed`。批量入口还会设置子进程的 `PYTHONHASHSEED`。加载模型前和调用 `fit` 前均重置随机状态，覆盖 LoRA 初始化。不同硬件仍可能存在数值差异。
- 主实验沿用 Chronos-2 在当前环境下的默认训练精度。两端训练精度不同，结果用于比较各自默认配置的预测效果。三个方案都沿用原有推理配置。
- 对比入口设置 `CHRONOS_BENCHMARK=1`，显存不足时退出以避免自动缩小批量。请保存日志，核对 `BENCHMARK_FIT` 传入的参数和 `BENCHMARK_TRAINER` 实际的训练参数。若 Trainer 的精度标志与方案不符，实验会中止。
- `reports/<设备>_<精度方案>_<时间戳>/` 下包含设置、每个模型每周的 `ts,actual,pre_value` 明细与汇总表 `wape.csv`。按时间戳一一对应，拒绝缺失、重复或非有限值。`wape_pct = 100 × Σ|预测值 − 真实值| / Σ|真实值|`，零电价点计入误差。每个模型的 `ALL` 行汇总全部 2688 个点。
- 运行 `python3 -m unittest test_run_benchmark` 可离线测试精度策略、时间对齐、WAPE 计算与模型版本选择。

#### 训练精度方案

两端使用相同的命令行选项。表中 FP32 和混合精度指 Trainer 训练策略，模型权重仍以 FP32 加载。

| 选项 | A800 | 950DT |
|---|---|---|
| `--precision default`（省略时采用） | BF16 + FP32，允许 TF32 | FP32，保留后端默认设置 |
| `--precision fp32` | FP32，关闭 TF32 | FP32，关闭 HF32 |
| `--precision bf16` | BF16 + FP32，允许 TF32 | BF16 + FP32，允许 HF32 |

直接运行 `ft_test.py` 或 `full_test.py` 时可用环境变量 `CHRONOS_TRAIN_PRECISION` 选择上述方案，默认值为 `default`。批量入口以 `--precision` 为准，仅对微调子进程传入所选训练方案。

#### 零 Dropout 补充实验

在两端命令末尾增加 `--zero-dropout`，可与任一精度方案组合。此模式跳过基模推理，将两种微调的基模 `dropout_rate` 及 LoRA 的 `lora_dropout` 均设为 0，保留磁盘上的原始基模。训练开始时会检查模型的 Dropout 模块及注意力层的概率，非零时中止。结果写入 `reports/<设备>_<精度方案>_dropout0_<时间戳>/`。

### 1. 五个入口文件

| 入口脚本 | 功能 | 输入 | 输出 | 运行方式 |
|---|---|---|---|---|
| `base_test.py` | 基模推理（Chronos-2 原始权重） | `input_data/sx-daprice-v3/infer/` 下所有预测时点的 4 个推理文件 | `output_data/chronos2_base/result_<时间戳>_<preDate>.{csv,json}` | `python base_test.py` |
| `ft_test.py` | LoRA 微调（`chronos2_lora`） | `input_data/sx-daprice-v3/fine/` 下最新系统/气象训练数据 | `save_model/chronos2_lora_<时间戳>/`（`config.json`、`model.safetensors`） | `python ft_test.py` |
| `full_test.py` | 全参微调（`chronos2_full`） | `input_data/sx-daprice-v3/fine/` 下最新系统/气象训练数据 | `save_model/chronos2_full_<时间戳>/`（`config.json`、`model.safetensors`） | `python full_test.py` |
| `ft_infer_test.py` | LoRA 微调模型推理 | `infer/` 下所有预测时点 + 指定 LoRA 模型版本 | `output_data/<modelVersion>/result_<时间戳>_<preDate>.{csv,json}` | `python ft_infer_test.py <modelVersion 或模型目录>`，如 `python ft_infer_test.py chronos2_lora_202612300812` |
| `full_infer_test.py` | 全参微调模型推理 | `infer/` 下所有预测时点 + 指定全参模型版本 | `output_data/<modelVersion>/result_<时间戳>_<preDate>.{csv,json}` | `python full_infer_test.py <modelVersion 或模型目录>`，如 `python full_infer_test.py chronos2_full_202612300814` |

说明：
- 三个推理脚本每次都会遍历 `infer/预测时点.txt` 中的全部日期（当前为 `20261103`、`20261110`、`20261117`、`20261124`），每个时点输出 672 条（7 天，15 分钟粒度）。
- 输出 CSV 列为 `ts,pre_value`，JSON 包含 `code/data/modelVersion/modelName`。
- `ft_test.py` 与 `full_test.py` 默认均训练 250 步；模型保存目录名即 `modelVersion`，推理脚本可直接引用。
- NPU 上的运行环境：容器 `cann-xiexin` 内 `/home/xiexin/xyf`（与宿主机 `/home/xiexin/xyf` 同一目录），使用系统 `python3`（torch 2.10.0+cpu、torch_npu 2.10.0.post7、chronos 3.0.0、transformers 5.12.1）。
- 当前评估直接读取已有的 11 月验证集。`build_val_dataset.py` 的主程序依赖旧版 12 月数据，当前实验只复用其中的指标函数。

### 2. 数据目录 `input_data/sx-daprice-v3/`

```
input_data/sx-daprice-v3/
├── fine/     # 微调训练数据
│   ├── sx_daprince_v2_微调_ossSysHis_20260101_20261230_WT20261230133749019.csv
│   └── sx_daprince_v2_微调_ossWeaHis_20260101_20261230_WT20261230133909390.csv
└── infer/    # 推理输入数据
    ├── 预测时点.txt
    ├── 20261103/
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile1_20261103_*.csv  # 系统历史
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile2_20261103_*.csv  # 系统未来
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile3_20261103_*.csv  # 气象历史
    │   └── 模型推理输入_sx-daprice-v2_inferenceFile4_20261103_*.csv  # 气象未来
    ├── 20261110/  # 同上结构
    ├── 20261117/  # 同上结构
    └── 20261124/  # 同上结构
```

**`fine/`（微调训练集）**
- `*ossSysHis*.csv`：系统侧训练数据，29184 行（当前覆盖 `2026-01-01 00:00` 至 `2026-10-31 23:45`，15 分钟粒度），含 `ts`、目标列 `day_ahead_clearing_price`、负荷/风光/水电实际值、系统负荷与风光预测、日前出清价等 14 列。
- `*ossWeaHis*.csv`：气象侧训练数据，29184 行、同样时间范围，首列 `ts`，其余为 11 个地市 7 类气象指标（辐照、80m/120m 风速、云量、温度、湿度、气压）加权所需的原始列（共 78 列）。
- 训练时使用 14 天上下文 + 7 天窗口滑窗构造样本，`local_test.find_fine_files()` 取目录下最新文件。

**`infer/`（推理输入集）**
- `预测时点.txt`：记录目标列 `day_ahead_clearing_price` 和各预测日期 `preDate`；`local_test.list_infer_dates()` 从中解析预测日期。
- 每个 `<preDate>` 子目录包含 4 个文件，命名规则 `模型推理输入_sx-daprice-v2_inferenceFile{1..4}_{preDate}_{后缀}.csv`，对应 `local_test.find_infer_files()` 中的 `sys_his / sys_fut / wea_his / wea_fut`：
  - `File1`（`sys_his`）：系统历史 + 目标真实值，1344 行（预测日前 14 天），14 列；
  - `File2`（`sys_fut`）：系统未来已知变量，672 行，7 列（另加日期日历特征后参与推理）；
  - `File3`（`wea_his`）：气象历史，1344 行，78 列；
  - `File4`（`wea_fut`）：气象未来，672 行，78 列。
- 文件编码为 UTF-8（带 BOM），首行为表头。

**`validation_data/`**：11 月验证数据（`val_dataset_20261103.csv`、`val_dataset_20261110.csv`、`val_dataset_20261117.csv`、`val_dataset_20261124.csv`），均为 `ts,actual` 两列，各 672 行，与三路推理输出的时间点对齐。







