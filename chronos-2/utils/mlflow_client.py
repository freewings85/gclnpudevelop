import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import mlflow
from mlflow.tracking import MlflowClient

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)



def configure_mlflow(ml_cfg: dict[str, Any]) -> MlflowClient:
    """
    根据配置文件初始化 MLflow 连接，并返回 MlflowClient。

    当 tracking uri、用户名、密码保存在 prod.ini 时，上传或下载模型前调用该函数。
    如果环境变量里已经设置了 MLFLOW_TRACKING_USERNAME、MLFLOW_TRACKING_PASSWORD、
    MLFLOW_TRACKING_URI，则优先使用环境变量。
    """

    if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = ml_cfg["username"]
    if not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        os.environ["MLFLOW_TRACKING_PASSWORD"] = ml_cfg["password"]
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or ml_cfg["uri"]
    if not tracking_uri:
        raise ValueError("MLflow tracking URI is missing")
    mlflow.set_tracking_uri(tracking_uri.strip())
    logger.info(f"MLflow tracking URI: {tracking_uri}")

    return MlflowClient()



class GenericMlflowClient:
    def __init__(self,experiment_name: str | None = None,mlflow_config: dict[str, Any] | None = None, client: MlflowClient | None = None):
        """
        创建一个可复用的 MLflow 操作客户端。

        experiment_name 用于指定上传时写入哪个实验。
        config_path 用于指定保存 MLflow 连接信息的配置文件。
        client 用于传入外部已经创建好的 MlflowClient。
        """
        self.client = client or configure_mlflow(mlflow_config)
        self.experiment_name = experiment_name
        if experiment_name:
            mlflow.set_experiment(experiment_name)

    def start_run(self, run_name=None):
        return mlflow.start_run(run_name=run_name)


    def get_model_version_and_aliases(self, model_name, alias=None, model_status="production"):

        """传了 alias：直接按该 alias 查版本，并返回 (版本号, alias)，不校验日期。
        没传 alias：先按 production 查版本，再从该版本的全部 aliases 中找格式为 YYYYMMDD 或 YYYYMMDD_v数字 的日期 alias，例如 20260724、20260724_v2。
        那么 matched_aliases 为空，当前代码会报：ValueError(... 没找到alias)
        """

        if alias:
            mv = self.client.get_model_version_by_alias(model_name, alias=alias)
            resolved_version = mv.version
            aliases = list(getattr(mv, "aliases", []) or [])

            logger.info(f"mlflow: {model_name} alias={alias} 对应版本为 {resolved_version}, aliases={aliases}")
            return resolved_version, alias

        mv = self.client.get_model_version_by_alias(model_name, alias=model_status)
        resolved_version = mv.version
        aliases = list(getattr(mv, "aliases", []) or [])
        logger.info(f"mlflow: {model_name} alias={model_status} 对应版本为 {resolved_version}, aliases={aliases}")

        pattern = re.compile(r"^\d{8}(?:_v\d+)?$|^\d{12}$", re.IGNORECASE)
        # 兼容三种格式：
        #   20260724            （8位日期）
        #   20260724_v2         （历史遗留的旧版本号后缀，保留兼容）
        #   202607241530         (12位：年月日时分)
        matched_aliases = [a for a in aliases if pattern.fullmatch(a)]
        if len(matched_aliases) > 1:
            raise ValueError(f"mlflow: model_name {model_name} version={resolved_version} 对应多个alias: {matched_aliases}")
        if len(matched_aliases) < 1:
            raise ValueError(f"mlflow: model_name {model_name}:{model_status}:{resolved_version} 没找到alias")
        return resolved_version, matched_aliases[0]



    def get_registered_aliases(self, model_name: str) -> set[str]:
        """获取某个 registered model 当前所有已被占用的 alias（跨所有 version）。"""
        try:
            rm = self.client.get_registered_model(model_name)
            # rm.aliases 是 {alias: version} 的 dict
            return set(getattr(rm, "aliases", {}) or {})
        except Exception:
            return set()


    def next_available_date_alias(self, model_name: str) -> str:
        """
        生成一个当前未被占用的日期类 alias。
        优先用 YYYYMMDD；如果当天已经被别的 version 占用，
        退化为精确到分钟的 YYYYMMDDHHMM，避免和已有 alias 冲突。
        """
        now = datetime.now()
        base_date = now.strftime("%Y%m%d")
        existing = self.get_registered_aliases(model_name)
        logger.info(f"{model_name}模型版本：{existing}")

        if base_date not in existing:
            return base_date

        # 当天 alias 已被占用 —— 用时刻代替
        minute_alias = now.strftime("%Y%m%d%H%M")
        if minute_alias in existing:
            # 同一分钟内也冲突的极端情况，直接报错让上层决定重试
            raise ValueError(f"mlflow: alias {minute_alias} 已存在，请稍后重试")
        return minute_alias



    def set_version_state(self,model_name: str,version: int | str,alias: str | list[str] , tags: Mapping[str, Any] | None = None,model_status: str="production") -> int:
        """
        给注册模型版本设置别名、阶段和标签。

        一般在模型注册成功后调用，用于把版本标记为 Production，
        或者写入模型类型、来源、训练时间范围等标签信息。
        """
        version_int = int(version)
        self.client.set_registered_model_alias(model_name, alias, version_int)
        self.client.set_registered_model_alias(model_name, model_status, version_int)
        for key, value in (tags or {}).items():
            self.client.set_model_version_tag(
                name=model_name,
                version=version_int,
                key=str(key),
                value=str(value),
            )
        return 



    def upload_artifact_model(self,
        local_model_path: str | Path,
        model_name: str,
        artifact_path: str,
        run_id: str | None = None,
        run_name: str | None = None,
        alias: str | list[str] | None = None,
        tags: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        model_status: str | None = None
    ) :
        """
        将本地文件或目录作为通用 MLflow 注册模型上传。

        会先把源路径记录为 MLflow artifact，同时写入 manifest.json，
        然后把该 artifact 路径注册成模型版本。
        AutoGluon 目录、Chronos 路径、集成模型都会复用这个底层上传逻辑。
        """

        # 没传 run_id：说明是独立上传，自动创建新 run
        if run_id is None:
            generated_run_name=run_name or datetime.now().strftime("%Y%m%d%H%M%S")
            # 模型上传到 MLflow artifact。并保留一部分源信息
            with self.start_run(run_name=generated_run_name) as run:
                return self.upload_artifact_model(
                    local_model_path=local_model_path,
                    model_name=model_name,
                    artifact_path=artifact_path,
                    run_name=generated_run_name,
                    run_id=run.info.run_id,
                    alias=alias,
                    tags=tags,
                    params=params,
                    metadata=metadata,
                    model_status=model_status,
                )

        # mlflow.log_params({k: str(v) for k, v in (params or {}).items()})
        # mlflow.set_tags({k: str(v) for k, v in (tags or {}).items()})
        run = self.client.get_run(run_id)
        existing_params = run.data.params
        for key, value in (params or {}).items():
            key = str(key)
            value = str(value)
            if key not in existing_params:
                self.client.log_param(run_id, key, value)
                existing_params[key] = value
            # self.client.log_param(run_id, str(key), str(value))
            elif existing_params[key] != value:
                logger.warning(f"Skip conflicting MLflow param: {key}={existing_params[key]}, attempted={value}",)

        for key, value in (tags or {}).items():
            self.client.set_tag(run_id, str(key), str(value))

        source_path = Path(local_model_path)
        # if source_path.is_dir():
        #     mlflow.log_artifacts(str(source_path), artifact_path=artifact_path)
        # else:
        #     mlflow.log_artifact(str(source_path), artifact_path=artifact_path)
        if source_path.is_dir():
            self.client.log_artifacts( run_id,str(source_path),artifact_path=artifact_path,)
        else:
            self.client.log_artifact(run_id,str(source_path),artifact_path=artifact_path,)

        manifest = {
            "artifact_path": artifact_path,
            "source_path": str(source_path),
            "metadata": dict(metadata or {}),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with tempfile.TemporaryDirectory(prefix="mlflow_manifest_") as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            # mlflow.log_artifact(run_id,str(manifest_path), artifact_path=artifact_path)
            self.client.log_artifact(run_id,str(manifest_path),artifact_path=artifact_path,)


        # 拿到相关标志位  创建模型名  把刚才上传的 artifact 目录注册成这个模型的一个新版本。
        # run_id = mlflow.active_run().info.run_id
        # source_uri = mlflow.get_artifact_uri(artifact_path)
        run_info = self.client.get_run(run_id).info
        source_uri = run_info.artifact_uri.rstrip("/")
        if artifact_path:
            source_uri = f"{source_uri}/{artifact_path.strip('/')}"


        try:
            self.client.create_registered_model(model_name)
        except Exception  as exc:
            logger.info(f"model registered failed: {str(exc)}")
            pass
        model_version = self.client.create_model_version(name=model_name,source=source_uri, run_id=run_id)

        # 给给注册模型版本设置别名、阶段和标签。
        if model_status:
            logger.info(f"上传测试版本：{model_status},{alias}")
            self.set_version_state(model_name, model_version.version, alias, tags,model_status)
        else:
            logger.info(f"上传生产版本：{model_status},{alias}")
            self.set_version_state(model_name, model_version.version, alias, tags)

        return 


    def download_model_file(self,model_name: str, alias: str | None = None,dst_path: str | Path | None = None) :
        """
        下载一个已注册的 MLflow 模型版本到本地目录。

        返回下载后的本地路径和实际解析到的版本号。
        该方法只负责下载 artifact，不负责加载具体模型对象；
        AutoGluon、Chronos、集成模型的加载由对应 download 方法完成。
        """
        
        #查看对应的version
        v_,alias_tag = self.get_model_version_and_aliases(model_name, alias=alias) 
        

        # 根据version查
        # model_uri = f"models:/{model_name}/{resolved_version}"   
        # 根据项目名和alias 找到模型版本
        model_uri = f"models:/{model_name}@{alias_tag}"
        dst_root = Path(dst_path) if dst_path else Path(tempfile.mkdtemp(prefix="mlflow_model_"))
        local_path = mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=str(dst_root))
        return Path(local_path)



    def load_autogluon_model(
        self,
        model_name: str | None = None,
        alias: str | None = None,
        dst_path: str | Path | None = None,  # 模型下载到得本地路径
        load_from_mlflow: bool = True,     # 从哪模型模型 
        local_model_path: str | Path | None = None,
        
        ) -> tuple[Any, str]:
        """
        加载 AutoGluon 模型，支持本地加载和 MLflow 加载两种方式。

        默认 load_from_mlflow=False，从 local_model_path 加载本地模型，返回版本号为version 或 "local"。
        load_from_mlflow=True 时，从 MLflow 下载 model_name 对应版本后加载，返回 MLflow 实际版本号。
        cleanup_after_load=True 只对 MLflow 下载目录生效，模型加载完成后删除下载目录。
        alias近支持 20260212_v1这种版本好，不支持其他的production等，不传则默认用production去找最新的版本,传的话就用传的找版本
        """
        from autogluon.tabular import TabularPredictor

        if load_from_mlflow:
            if not model_name:
                raise ValueError("load_from_mlflow=True 时必须传 model_name")
            local_path = self.download_model_file(model_name,  alias=alias, dst_path=dst_path)
        else:
            if not local_model_path:
                raise ValueError("load_from_mlflow=False 时必须传 local_model_path")
            local_path = Path(local_model_path)

        predictor = TabularPredictor.load(str(local_path),require_py_version_match=False)
        try:
            predictor.persist(models="all")
        except Exception as exc:
            logger.warning(f"AutoGluon predictor persist failed: {exc}")
        finally:
            if local_path.is_dir():
                shutil.rmtree(local_path, ignore_errors=True)
            elif local_path.exists():
                local_path.unlink()

        return predictor



if __name__ == "__main__":
    pass


   