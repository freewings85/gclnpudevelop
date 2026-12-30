from typing import Any

def success(data: Any,model_version:str=None,model_name=None) -> dict:
    return {
        "code": 1,
        "msg": "success",
        "data": data,
        "modelVersion":model_version,
        "modelName": model_name
    }


def fail(msg: str,model_version:str=None,model_name=None) -> dict:
    return {
        "code": 0,
        "msg": msg,
        "data": "",
        "modelVersion":model_version,
        "modelName": model_name
    }
