# utils 通用工具说明

该目录主要放项目通用能力，包括配置读取、IoTDB 访问、OSS 文件读写、MLflow 模型上传下载、接口返回格式封装。

## 文件总览

| 文件 | 作用 |
| --- | --- |
| `__init__.py` | 标记 `utils` 为 Python 包，目前没有额外逻辑。 |
| `loader_config.py` | 读取 ini 配置文件，支持通过环境变量或传参指定配置路径。 |
| `iotdb_client.py` | 封装 IoTDB 连接池、SQL 查询、建库建表、分批读取等能力。 |
| `oss_client.py` | 封装阿里云 OSS 的文件上传、下载、读取、目录遍历等能力。 |
| `mlflow_client.py` | 封装 MLflow 连接、模型 artifact 上传注册、版本别名设置、模型下载和 AutoGluon 加载。 |
| `response.py` | 统一接口成功和失败返回结构。 |



## `loader_config.py`

用于读取项目 ini 配置文件，例如 `dev.ini`、`prod.ini`。

### `BaseConfig`

配置读取类，使用单例模式，避免同一路径重复初始化。

### `BaseConfig.__new__`

创建单例对象。同一个进程里多次实例化 `BaseConfig` 时，会复用同一个对象。

### `BaseConfig.__init__(config_path=None, encoding="utf-8")`

初始化配置读取器。

- `config_path` 不传时，会读取环境变量 `APP_ENV`，默认使用 `dev.ini`。
- `APP_CONFIG_PATH` 存在时优先使用该环境变量指定的完整路径。
- 支持绝对路径，也支持相对 `loader_config.py` 所在目录的配置文件名。

### `BaseConfig._resolve_config_path(config_path)`

解析最终使用的配置文件路径。

优先级：

1. 环境变量 `APP_CONFIG_PATH`
2. 传入的 `config_path`
3. 环境变量 `APP_ENV` 生成的 `{env}.ini`
4. 默认 `dev.ini`

### `BaseConfig._download_config()`

读取本地 ini 配置文件，并返回 `configparser.ConfigParser` 对象。

如果配置文件不存在，会抛出 `ValueError`。

### `BaseConfig.get_config(section=None)`

获取配置内容。

- 传入 `section` 时，返回该配置节的字典。
- 不传 `section` 时，返回整个配置文件的字典结构。
- 如果指定的配置节不存在，会抛出 `KeyError`。





## `iotdb_client.py`

用于连接 IoTDB，并封装常用数据库操作。该类内部使用 `TableSessionPool` 连接池。

### `IotdbClient`

IoTDB 客户端类，使用单例模式，负责初始化连接池并执行 SQL。

### `IotdbClient.__new__(config, database=None, time_zone="UTC+8")`

创建单例客户端对象，避免重复创建多个 IoTDB 客户端实例。

### `IotdbClient.__init__(config, database=None, time_zone="UTC+8")`

初始化 IoTDB 连接参数和连接池。

从 `config` 中读取：

- `host`
- `port`
- `user`
- `password`
- 可选 `database`

### `IotdbClient._exist_database(database, config)`

确定当前使用的数据库。

优先使用传入的 `database`，否则使用配置里的 `database`。如果都没有配置，会提示后续 SQL 需要使用完整库表路径。

### `IotdbClient._init_session()`

初始化单个 `TableSession` 连接。

当前主要保留为备用能力，实际查询主要使用连接池。

### `IotdbClient._init_session_pool(max_pool_size=5, fetch_size=2048, wait_timeout_in_ms=180000)`

初始化 IoTDB 连接池。

默认连接池最大连接数为 5，查询 fetch size 为 2048，等待超时时间为 180 秒。

### `IotdbClient.create_database(database_name)`

创建 IoTDB 数据库。

内部执行：

```sql
CREATE DATABASE {database_name}
```

### `IotdbClient.create_table(query, table_name=None)`

执行建表 SQL。

`query` 由调用方传入，函数只负责获取连接、执行 SQL、释放连接。

### `IotdbClient.use_database(database)`

切换当前使用的数据库。

内部执行：

```sql
USE {database}
```

并返回当前客户端对象。

### `IotdbClient.execute_query(query, timeout_ms=180000, max_retry=3)`

执行查询 SQL，并返回 pandas `DataFrame`。

支持超时重试：

- 默认最多重试 3 次。
- 只有 timeout 类型异常会重试。
- 非 timeout 异常会直接抛出。

### `IotdbClient.execute_non_query(query)`

执行非查询 SQL，例如删除、插入、修改结构等。

该方法不返回查询结果。

### `IotdbClient.insert_data(query)`

执行插入数据 SQL。

本质上也是非查询 SQL 的封装，执行完成后释放连接。

### `IotdbClient.add_columns(table_name, cols, col_type="FLOAT")`

批量给表增加列。

- `table_name`：表名。
- `cols`：需要新增的列名列表。
- `col_type`：新增列类型，默认 `FLOAT`。

如果列已经存在，会跳过并打印提示。

### `IotdbClient.read_data_by_columns(table_name, columns, start_time=0, batch_size=10000, timeout_ms=180000)`

按时间顺序分批读取指定列，避免一次性读取太多数据。

每批执行类似：

```sql
SELECT {columns}
FROM {table_name}
WHERE time > {start_time}
ORDER BY time
LIMIT {batch_size}
```

最终将所有批次合并成一个 `DataFrame`。

### `IotdbClient.fetch_data_by_chunk(sql, chunk_size=100000, timeout_ms=180000)`

对任意查询 SQL 追加 `LIMIT` 和 `OFFSET`，分批读取数据。

适合完整 SQL 已经由调用方拼好，只需要分页拉取的场景。

### `IotdbClient.show_databases(timeout_ms=180000)`

查询当前 IoTDB 中所有数据库。

内部执行：

```sql
SHOW DATABASES
```

### `IotdbClient.show_tables(database=None, timeout_ms=180000)`

查询当前数据库下的表。

如果客户端没有设置数据库，则需要通过 `database` 参数指定。

### `IotdbClient.show_table_columns(table_name, database=None, timeout_ms=180000)`

查询表字段列表。

内部执行：

```sql
DESCRIBE {table_name}
```

或：

```sql
DESCRIBE {database}.{table_name}
```

返回字段名列表。

### `IotdbClient.show_table_time(table_name, timeout_ms=18000)`

查询表数据的最大时间和最小时间。

内部执行：

```sql
SELECT MAX(time) AS max_time, MIN(time) AS min_time FROM {table_name}
```

返回 `(max_time, min_time)`。

### `IotdbClient.reconnect()`

重新初始化 IoTDB session。

注意：当前代码里调用了 `self.close()`，但类中没有定义 `close` 方法，使用前需要确认运行路径是否会触发该函数。

### `IotdbClient.__enter__()`

支持 `with IotdbClient(...) as client:` 语法，进入上下文时返回客户端对象。

### `IotdbClient.__exit__(exc_type, exc_val, exc_tb)`

支持上下文管理器退出逻辑。

注意：当前代码里调用了 `self.close()`，但类中没有定义 `close` 方法，使用 `with` 语法前需要补充或确认关闭逻辑。







## `oss_client.py`

用于连接阿里云 OSS，封装文件上传、下载、读取和目录遍历。

### `OSSClient`

OSS 客户端类。初始化时会根据配置创建 `oss2.Bucket` 对象。

### `OSSClient.__init__(config, bucket_name=None)`

初始化 OSS 连接参数。

从 `config` 中读取：

- `access_key_id`
- `access_key_secret`
- `endpoint`
- 可选 `bucket_name`

### `OSSClient._exist_bucket(bucket_name, config)`

确定当前使用的 bucket。

优先使用传入的 `bucket_name`，否则使用配置里的 `bucket_name`。如果都没有配置，会抛出 `ValueError`。

### `OSSClient._init_bucket()`

初始化 OSS bucket 连接。

内部创建：

- `oss2.Auth`
- `oss2.Bucket`

### `OSSClient.get_metainfo(key_path)`

获取 OSS 文件的元信息。

`key_path` 是 OSS 对象路径，例如 `data/demo.parquet`。

### `OSSClient.get_meta_size(key_path)`

获取 OSS 文件大小。

返回值单位当前按代码逻辑为 KB 左右，即字节数除以 1000。

### `OSSClient.read_file(oss_key, file_type="parquet")`

读取 OSS 文件并按类型解析。

支持：

- `text`：返回字符串。
- `csv`：返回 pandas `DataFrame`，优先 `utf8`，失败后尝试 `gbk`。
- `image`：返回 PIL Image。
- `xlsx`：返回 pandas `DataFrame`。
- `parquet`：返回 pandas `DataFrame`。
- 其他类型：返回原始二进制内容。

### `OSSClient.read_parquet_in_chunks(oss_key, chunk_size=100000)`

下载 parquet 文件到临时文件，然后按行数分块读取。

每次 `yield` 一个 pandas `DataFrame`。

### `OSSClient.read_parquet_in_chunks_v2(oss_key, chunk_size=100000)`

使用 `pyarrow.parquet.ParquetFile.iter_batches` 分批读取 parquet。

相比 `read_parquet_in_chunks`，该方法按 Arrow batch 读取，更适合大文件分批处理。

### `OSSClient.download_file(oss_key)`

下载 OSS 文件内容。

返回原始二进制数据。

### `OSSClient.download_local(oss_key, local_path=None)`

下载 OSS 文件。

如果传入 `local_path`，会保存到本地文件。当前实现没有显式返回下载数据。

### `OSSClient.upload_file(local_path, oss_key)`

上传本地文件到 OSS。

- `local_path`：本地文件路径。
- `oss_key`：上传到 OSS 后的对象路径。

### `OSSClient.upload_data(df, oss_key, file_format="parquet", engine="pyarrow")`

将 pandas `DataFrame` 直接写入内存并上传 OSS。

支持：

- `parquet`
- `csv`

### `OSSClient.upload_data_by_tempfile(df, oss_key_path, file_type="csv", engine="pyarrow")`

将 pandas `DataFrame` 先写入临时 CSV 文件，再通过临时文件上传 OSS。

适合数据量较大、不希望一次性全部写入内存 buffer 的场景。

### `OSSClient.list_files(prefix="")`

列出指定前缀下的 OSS 文件。

返回对象 key 列表。

### `OSSClient._get_all_directories_recursive(prefix="", delimiter="/")`

递归获取 OSS 指定前缀下的所有目录。

这是内部方法，主要给 `get_leaf_directories_with_files` 使用。

### `OSSClient.get_leaf_directories_with_files(prefix="", delimiter="/")`

获取包含真实文件的叶子目录。

会递归遍历目录结构，只返回最底层且包含文件的目录。

### `OSSClient.list_directories(prefix="", delimiter="/")`

获取指定前缀下的直接子目录。

不会递归，只返回当前层级的目录。

### `OSSClient.get_directory_tree(prefix="", delimiter="/")`

递归获取 OSS 目录树。

返回字典结构，用于展示指定前缀下的多级目录。











## `mlflow_client.py`

用于连接 MLflow，并支持把本地模型目录或文件上传为 MLflow artifact，再注册成模型版本。当前主要服务 AutoGluon 模型，也可以复用为通用 artifact 模型上传下载。

### `configure_mlflow(ml_cfg)`

根据配置初始化 MLflow 连接，并返回 `MlflowClient`。

使用配置项：

- `username`
- `password`
- `uri`

环境变量优先级更高：

- `MLFLOW_TRACKING_USERNAME`
- `MLFLOW_TRACKING_PASSWORD`
- `MLFLOW_TRACKING_URI`

### `GenericMlflowClient`

通用 MLflow 客户端类，封装实验设置、run 创建、模型上传、模型版本别名管理、模型下载和 AutoGluon 加载。

### `GenericMlflowClient.__init__(experiment_name=None, mlflow_config=None, client=None)`

初始化 MLflow 客户端。

- `experiment_name`：指定 MLflow experiment。
- `mlflow_config`：MLflow 连接配置。
- `client`：外部传入的 `MlflowClient`，传入后不会重新配置连接。

### `GenericMlflowClient.start_run(run_name=None)`

创建一个 MLflow run。

等价于调用：

```python
mlflow.start_run(run_name=run_name)
```

### `GenericMlflowClient.get_model_version_and_aliases(model_name, alias=None, model_status="production")`

解析要使用的模型版本和业务 alias。

逻辑：

- 如果传入 `alias`，直接通过该 alias 查找模型版本。
- 如果不传 `alias`，先通过 `model_status` alias 查找版本，默认是 `production`。
- 找到版本后，再从该版本的 aliases 中匹配形如 `数字_v数字` 的业务 alias，例如 `20260601_v1`。
- 如果匹配到多个业务 alias，会抛出异常。
- 如果没有匹配到业务 alias，也会抛出异常。

返回：

```python
(resolved_version, alias_tag)
```

### `GenericMlflowClient.set_version_state(model_name, version, alias, tags=None, model_status="production")`

给 MLflow 注册模型版本设置 alias 和标签。

当前逻辑：

- 给该版本设置传入的 `alias`。
- 给该版本设置 `model_status` alias，默认是 `production`。
- 写入 `tags` 到模型版本上。

用途是上传模型后，把新版本标记为可被下载或推理使用的版本。

### `GenericMlflowClient.upload_artifact_model(local_model_path, model_name, artifact_path, run_name=None, alias=None, tags=None, params=None, metadata=None)`

上传本地模型文件或目录到 MLflow，并注册成模型版本。

流程：

1. 创建 MLflow run。
2. 写入 params。
3. 写入 tags。
4. 将 `local_model_path` 上传到指定 `artifact_path`。
5. 生成并上传 `manifest.json`，记录 artifact 路径、源路径、元信息、创建时间。
6. 创建或复用 registered model。
7. 将 artifact 目录注册为一个新的模型版本。
8. 调用 `set_version_state` 设置 alias 和 tags。

适合 AutoGluon 目录、Chronos 模型目录、多个模型集成目录等通用 artifact 上传场景。

### `GenericMlflowClient.download_model_file(model_name, alias=None, dst_path=None)`

从 MLflow 下载注册模型对应的 artifact 到本地。

逻辑：

1. 调用 `get_model_version_and_aliases` 解析版本和 alias。
2. 组装模型 URI：`models:/{model_name}@{alias_tag}`。
3. 下载 artifact 到 `dst_path`。
4. 如果不传 `dst_path`，会创建临时目录。

返回下载后的本地路径。

### `GenericMlflowClient.load_autogluon_model(model_name=None, alias=None, dst_path=None, load_from_mlflow=True, local_model_path=None)`

加载 AutoGluon 模型。

支持两种方式：

- `load_from_mlflow=True`：从 MLflow 下载模型后加载。
- `load_from_mlflow=False`：从 `local_model_path` 指定的本地目录加载。

加载逻辑：

1. 根据参数确定模型目录。
2. 使用 `autogluon.tabular.TabularPredictor.load` 加载模型。
3. 尝试执行 `predictor.persist(models="all")`。
4. 当前代码会在 `finally` 中删除 `local_path`。

注意：如果使用本地模型加载，当前实现也会删除 `local_model_path`，使用前需要确认是否符合预期。















## `response.py`

用于统一接口返回结构。

### `success(data, mlmdVersion=None, mlmdName=None)`

返回成功响应。

返回结构包含：

- `code: 1`
- `msg: "success"`
- `data`
- `status: True`
- `modelName: "TSA"`
- `mlmdVersion`
- `mlmdName`

### `fail(msg, mdversion=None, mlmodelname=None)`

返回失败响应。

返回结构包含：

- `code: 0`
- `msg`
- `data: ""`
- `status: False`
- `modelName: "TSA"`
- `mlmdVersion`
- `mlmdName`

## 运行注意

- `iotdb_client.py`、`oss_client.py`、`mlflow_client.py` 文件底部都有 `if __name__ == "__main__":` 示例代码，直接运行这些文件会执行示例逻辑。
- `mlflow_client.py` 的示例代码会上传模型到 MLflow，正式服务启动时不要直接运行该文件。
- 作为模块导入时，`if __name__ == "__main__":` 中的示例代码不会执行。
