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

### 1. 五个入口文件

| 入口脚本 | 功能 | 输入 | 输出 | 运行方式 |
|---|---|---|---|---|
| `base_test.py` | 基模推理（Chronos-2 原始权重） | `input_data/sx-daprice-v3/infer/` 下所有预测时点的 4 个推理文件 | `output_data/chronos2_base/result_<时间戳>_<preDate>.{csv,json}` | `python base_test.py` |
| `ft_test.py` | LoRA 微调（`chronos2_lora`） | `input_data/sx-daprice-v3/fine/` 下最新系统/气象训练数据 | `save_model/chronos2_lora_<时间戳>/`（`config.json`、`model.safetensors`） | `python ft_test.py` |
| `full_test.py` | 全参微调（`chronos2_full`） | `input_data/sx-daprice-v3/fine/` 下最新系统/气象训练数据 | `save_model/chronos2_full_<时间戳>/`（`config.json`、`model.safetensors`） | `python full_test.py` |
| `ft_infer_test.py` | LoRA 微调模型推理 | `infer/` 下所有预测时点 + 指定 LoRA 模型版本 | `output_data/<modelVersion>/result_<时间戳>_<preDate>.{csv,json}` | `python ft_infer_test.py <modelVersion 或模型目录>`，如 `python ft_infer_test.py chronos2_lora_202612300812` |
| `full_infer_test.py` | 全参微调模型推理 | `infer/` 下所有预测时点 + 指定全参模型版本 | `output_data/<modelVersion>/result_<时间戳>_<preDate>.{csv,json}` | `python full_infer_test.py <modelVersion 或模型目录>`，如 `python full_infer_test.py chronos2_full_202612300814` |

说明：
- 五个脚本每次都会遍历 `infer/预测时点.txt` 中的全部日期（当前为 `20261201`、`20261208`、`20261215`），每个时点输出 672 条（7 天，15 分钟粒度）。
- 输出 CSV 列为 `ts,pre_value`，JSON 包含 `code/data/modelVersion/modelName`。
- `ft_test.py` 与 `full_test.py` 默认均训练 250 步；模型保存目录名即 `modelVersion`，推理脚本可直接引用。
- NPU 上的运行环境：容器 `cann-xiexin` 内 `/home/xiexin/xyf`（与宿主机 `/home/xiexin/xyf` 同一目录），使用系统 `python3`（torch 2.10.0+cpu、torch_npu 2.10.0.post7、chronos 3.0.0、transformers 5.12.1）。
- 其他辅助文件：`build_val_dataset.py` 基于 12 月训练数据真实值与三路推理结果生成 `validation_data/val_dataset_<preDate>.csv`（列 `ts,actual`）。

### 2. 数据目录 `input_data/sx-daprice-v3/`

```
input_data/sx-daprice-v3/
├── fine/     # 微调训练数据
│   ├── sx_daprince_v2_微调_ossSysHis_20260101_20261230_WT20261230133749019.csv
│   └── sx_daprince_v2_微调_ossWeaHis_20260101_20261230_WT20261230133909390.csv
└── infer/    # 推理输入数据
    ├── 预测时点.txt
    ├── 20261201/
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile1_20261201_*.csv  # 系统历史
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile2_20261201_*.csv  # 系统未来
    │   ├── 模型推理输入_sx-daprice-v2_inferenceFile3_20261201_*.csv  # 气象历史
    │   └── 模型推理输入_sx-daprice-v2_inferenceFile4_20261201_*.csv  # 气象未来
    ├── 20261208/  # 同上结构
    └── 20261215/  # 同上结构
```

**`fine/`（微调训练集）**
- `*ossSysHis*.csv`：系统侧训练数据，32064 行（已删除 2026 年 12 月数据，当前覆盖 `2026-01-01 00:00` 至 `2026-11-30 23:45`，15 分钟粒度），含 `ts`、目标列 `day_ahead_clearing_price`、负荷/风光/水电实际值、系统负荷与风光预测、日前出清价等 14 列。
- `*ossWeaHis*.csv`：气象侧训练数据，32064 行、同样时间范围，首列 `ts`，其余为 11 个地市 7 类气象指标（辐照、80m/120m 风速、云量、温度、湿度、气压）加权所需的原始列（共 78 列）。
- 训练时使用 14 天上下文 + 7 天窗口滑窗构造样本，`local_test.find_fine_files()` 取目录下最新文件。

**`infer/`（推理输入集）**
- `预测时点.txt`：记录目标列 `day_ahead_clearing_price` 以及各预测时点的 OSS 文件映射与 `preDate`；`local_test.list_infer_dates()` 从中解析预测日期。
- 每个 `<preDate>` 子目录包含 4 个文件，命名规则 `模型推理输入_sx-daprice-v2_inferenceFile{1..4}_{preDate}_{时间戳}.csv`，对应 `local_test.find_infer_files()` 中的 `sys_his / sys_fut / wea_his / wea_fut`：
  - `File1`（`sys_his`）：系统历史 + 目标真实值，1344 行（预测日前 14 天），14 列；
  - `File2`（`sys_fut`）：系统未来已知变量，576 行，7 列（另加日期日历特征后参与推理）；
  - `File3`（`wea_his`）：气象历史，1344 行，78 列；
  - `File4`（`wea_fut`）：气象未来，672 行，78 列。
- 文件编码为 UTF-8（带 BOM），首行为表头。

**`validation_data/`**：由 `build_val_dataset.py` 生成的 12 月验证数据（`val_dataset_20261201.csv`、`val_dataset_20261208.csv`、`val_dataset_20261215.csv`），均为 `ts,actual` 两列，各 672 行，与三路推理输出的时间点对齐。







