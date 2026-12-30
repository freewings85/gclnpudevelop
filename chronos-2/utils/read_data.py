import sys
from pathlib import Path
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from utils.loader_config import BaseConfig
from utils.oss_client import OSSClient
from urllib.parse import urlparse

base_config_path = PROJECT_ROOT /"config"/ "prod.ini"
basecfg = BaseConfig(base_config_path)
oss_client = OSSClient(basecfg.get_config("oss_access"))


SUPPORTED_FILE_TYPES = {"xlsx", "xls", "csv"}

def parse_oss_path(raw_path: str) -> tuple[str, str]:
    """解析文件路径并返回 OSS 对象路径和文件类型。"""
    parsed = urlparse(raw_path)
    file_type = Path(parsed.path).suffix.lower().lstrip(".")

    
    if file_type not in SUPPORTED_FILE_TYPES:
        raise ValueError(f"不支持的数据格式: {file_type or '未知'}，")
    if parsed.scheme == "oss":
        # 延续原代码逻辑：oss_client 已经配置了 bucket
        object_path = parsed.path.lstrip("/")
    else:
        object_path = raw_path

    return object_path, file_type


def read_input_file(raw_path: str, time_column: str) -> pd.DataFrame:
    """读取并按照时间字段排序单个输入文件。"""

    object_path, file_type = parse_oss_path(raw_path)
    dataframe = oss_client.read_file(object_path, file_type)

    if time_column not in dataframe.columns:
        raise ValueError(
            f"文件 {raw_path} 中不存在时间字段 {time_column!r}"
        )

    return dataframe.sort_values(time_column).reset_index(drop=True)


def read_input_file_local(raw_path: str, time_column: str) -> pd.DataFrame:
    """读取并按照时间字段排序单个输入文件。"""

    # object_path, file_type = parse_oss_path(raw_path)
    # dataframe = oss_client.read_file(object_path, file_type)
    dataframe = pd.read_csv(raw_path)

    if time_column not in dataframe.columns:
        raise ValueError(
            f"文件 {raw_path} 中不存在时间字段 {time_column!r}"
        )

    return dataframe.sort_values(time_column).reset_index(drop=True)


def read_all_inputs(req,time_col) -> dict[str, pd.DataFrame]:
    """读取请求中的全部 OSS 输入文件。"""
    input_data: dict[str, pd.DataFrame] = {}
    for field_name in ["ossSysHis", "ossWeaHis","ossSysFut", "ossWeaFut"]:
        raw_path = getattr(req, field_name, None)

        # 当前字段定义为 Optional，因此未传时直接跳过
        if not raw_path:
            continue
        # input_data[field_name] = read_input_file(raw_path=raw_path,time_column=time_col)
        input_data[field_name] = read_input_file_local(raw_path=raw_path,time_column=time_col)

    if not input_data:
        raise ValueError("至少需要提供一个输入文件地址")
    return input_data



if __name__ == "__main__":
    from types import SimpleNamespace
    sys_his = "wide-table/algorithmWideTable/SHANXI/20260724/山西实时电价历史系统数据1_WT20260724115149109.csv"
    wea_his = "wide-table/algorithmWideTable/SHANXI/20260724/山西实时电价历史气象数据1_WT20260724115111801.csv"

    req = SimpleNamespace(
        ossSysHis=sys_his,
        ossWeaHis=wea_his,
        ossSysFut=None,
        ossWeaFut=None,
        time="ts",  # 替换为 CSV 中真实的时间列名
    )

    result = read_all_inputs(req)

    for field_name, dataframe in result.items():
        print(field_name, dataframe.shape)