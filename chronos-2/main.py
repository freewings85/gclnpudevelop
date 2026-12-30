# -*- coding: utf-8 -*-

from pathlib import Path
import sys, os, traceback
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import re
import random
import uvicorn
import torch
import pandas as pd
import numpy as np
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel

from utils.response import success, fail
from utils.read_data import read_all_inputs
from utils.check_data import validate_all_data,check_lat_lng  # 数据检查可选，非必要
from model_service import model_train,model_predict
from selfconfig import registered_name
from local_test import timeCol, targetCol, freqTs, seqLen, predLen, baseChronosPath, modelFinetunePath

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 设置随机数
def set_seed(seed):
    """
    固定所有可能的随机种子，以保证实验的可复现性。
    """
    # Python内置随机数生成器
    random.seed(seed)

    # NumPy随机数生成器
    np.random.seed(seed)

    # PyTorch CPU随机数生成器
    torch.manual_seed(seed)

    # PyTorch GPU随机数生成器（如果使用GPU）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        # 为所有GPU设置种子
        torch.cuda.manual_seed_all(seed)

        # 禁用cuDNN的非确定性算法，以保证结果一致
        # 注意：这可能会稍微降低训练速度
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # PyTorch NPU随机数生成器（如果使用NPU）
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
seed = 42
set_seed(42)


project_name = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
app = FastAPI(title=project_name)


@app.post(f"/shanxi/{project_name}/health")
def health() -> dict:
    return success([{"service": "ok"}],model_name=registered_name)


class Request(BaseModel):
    """根据需求调整"""
    ossSysHis: str
    ossWeaHis: str
    ossSysFut: str
    ossWeaFut: str
    preDate: str
    modelVersion: str
    seqLen: int = seqLen
    predLen: int = predLen
    freqTs: int = freqTs
    timeCol: str = timeCol
    targetCol: str = targetCol
    baseChronosPath: str = baseChronosPath
    modelFinetunePath: str = modelFinetunePath


@app.post(f"/shanxi/{project_name}/inference")
async def inference(req: Request):
    try:
        inputs = read_all_inputs(req,req.timeCol)
        validate_all_data(datasets=inputs, time_col=req.timeCol, freq_ts=req.freqTs)
        check_lat_lng(inputs.get("ossWeaHis"))

        data, version_tags, model_name=model_predict(
            sys_his=inputs.get("ossSysHis"),
            wea_his=inputs.get("ossWeaHis"),
            sys_fut=inputs.get("ossSysFut"),
            wea_fut=inputs.get("ossWeaFut"),
            pre_date=req.preDate,
            seq_len=req.seqLen,
            pred_len=req.predLen,
            freq_ts=req.freqTs,
            time_col=req.timeCol,
            target_col=req.targetCol,
            model_version=req.modelVersion,
            model_path=req.modelFinetunePath,
            base_model_path=req.baseChronosPath)
        return success(data, version_tags, model_name)
    except Exception as exc:
        logger.error(f"Error: {str(exc)}\n{traceback.format_exc()}")
        return fail(str(exc), req.modelVersion, registered_name)


class FinetunRequest(BaseModel):
    """根据需求调整"""
    ossSysHis: str
    ossWeaHis: str
    modelType: Optional[str] = None
    modelFineLabel: Optional[str] = None
    seqLen: int = seqLen
    predLen: int = predLen
    freqTs: int = freqTs
    timeCol: str = timeCol
    targetCol: str = targetCol
    baseChronosPath: str = baseChronosPath
    modelFinetunePath: str = modelFinetunePath


@app.post(f"/shanxi/{project_name}/finetune")
async def finetune(req: FinetunRequest):
    try:
        inputs = read_all_inputs(req,req.timeCol)
        validate_all_data(datasets=inputs, time_col=req.timeCol, freq_ts=req.freqTs)
        check_lat_lng(inputs.get("ossWeaHis"))

        data, version_tags, model_name=model_train(
            sys_his=inputs.get("ossSysHis"),
            wea_his=inputs.get("ossWeaHis"),
            pred_len=req.predLen,
            seq_len=req.seqLen,
            freq_ts=req.freqTs,
            time_col=req.timeCol,
            target_col=req.targetCol,
            model_type=req.modelType,
            model_fine_label=req.modelFineLabel,
            model_path=req.baseChronosPath,
            model_finetune_path=req.modelFinetunePath,
            )
        return success(data, version_tags, model_name)

    except Exception as exc:
        logger.error(f"Error: {str(exc)}\n{traceback.format_exc()}")
        return fail(str(exc), None, registered_name)


if __name__ == "__main__":
    # 服务开启
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8090,
        reload=False,
        workers=1,
        log_level="info"
    )

    # # 调试推理接口
    # import asyncio
    # from types import SimpleNamespace
    # ossSysHis = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_系统_历史_20260831_WT20260831155557873.csv"
    # ossSysFut = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_系统_未来_20260831_WT20260831155419899.csv"
    # ossWeaHis = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_气象_历史_20260831_WT20260831155625545.csv"
    # ossWeaFut = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_气象_未来_20260831_WT20260831155745508.csv"
    # req = SimpleNamespace(
    #     ossSysHis=ossSysHis, ossWeaHis=ossWeaHis,
    #     ossSysFut=ossSysFut, ossWeaFut=ossWeaFut,
    #     preDate="2026-08-20", modelVersion="20260831",
    # )
    # res = asyncio.run(inference(req))   # 关键：包 asyncio.run()
    # print(res)

    # # 调试微调接口
    # import asyncio
    # from types import SimpleNamespace
    # ossSysHis = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_系统_历史_20260831_WT20260831171250827.csv"
    # ossWeaHis = "wide-table/algorithmWideTable/SHANXI/20260831/算法训练集_日前_气象_历史_20260831_WT20260831171339001.csv"
    # req = SimpleNamespace(
    #    ossSysHis=ossSysHis, ossWeaHis=ossWeaHis,
    #    modelType="test"
    # )
    # res = asyncio.run(finetune(req))   # 关键：包 asyncio.run()
    # print(res)





