# -*- coding: utf-8 -*-
"""Chronos-2 LoRA 微调测试：读取 input_data/sx-daprice-v3/fine 下训练数据并保存模型。"""

import sys
from pathlib import Path

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import local_test as cfg


def main():
    from model_service import model_train

    ossSysFine, ossWeaFine = cfg.find_fine_files()
    print(f"系统微调数据: {ossSysFine}")
    print(f"气象微调数据: {ossWeaFine}")
    sys_his = pd.read_csv(ossSysFine, encoding="utf-8-sig")
    wea_his = pd.read_csv(ossWeaFine, encoding="utf-8-sig")
    print(f"训练数据形状: sys={sys_his.shape}, wea={wea_his.shape}")

    data, version_tags, model_name = model_train(
        sys_his=sys_his,
        wea_his=wea_his,
        pred_len=cfg.predLen,
        seq_len=cfg.seqLen,
        freq_ts=cfg.freqTs,
        time_col=cfg.timeCol,
        target_col=cfg.targetCol,
        model_type="test",
        model_path=cfg.baseChronosPath,
        model_fine_label="chronos2_lora",
        model_finetune_path=cfg.modelFinetunePath,
    )
    print(f"微调完成：{data}")
    print(f"模型版本：{version_tags}")
    print(f"微调模型已保存：{Path(cfg.modelFinetunePath) / version_tags}")


if __name__ == "__main__":
    main()
