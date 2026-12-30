import configparser
import os
import warnings
warnings.filterwarnings("ignore")


class BaseConfig:
    _instance = None  # 单例实例

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path=None, encoding='utf-8'):
        """
        初始化基本配置和oss配置地址，初始化基本配置，只在第一次真正执行
        """
        resolved_config_path = self._resolve_config_path(config_path)

        if (
            hasattr(self, "_initialized")
            and self._initialized
            and getattr(self, "config_path", None) == resolved_config_path
        ):
            return  # 避免重复初始化
        self._initialized = True  # 标记初始化已完成

        # 配置地址
        self.encoding = encoding
        currect_path = os.path.abspath(__file__)
        self.config_path = resolved_config_path
        self.config = self._download_config()

    def _resolve_config_path(self, config_path):
        env_config_path = os.getenv("APP_CONFIG_PATH")
        if env_config_path:
            return env_config_path

        if config_path:
            config_name = config_path
        else:
            config_env = os.getenv("APP_ENV", "dev").strip().lower() or "dev"
            config_name = f"{config_env}.ini"

        if os.path.isabs(config_name):
            return config_name

        currect_path = os.path.abspath(__file__)
        return os.path.join(os.path.dirname(currect_path), config_name)

    def _download_config(self):
        """
        下载或读取配置
        """
        configp = configparser.ConfigParser()
        if os.path.exists(self.config_path):
            print(f"读取本地配置文件")
            configp.read(self.config_path, encoding=self.encoding)
        else:
            raise ValueError("配置文件不存在")
        return configp

    def get_config(self, section=None):
        """
        获取配置：
        - section: 配置节名，如果指定返回该节的 dict
        - 如果不指定 section，返回整个配置文件的 dict，格式为 {section: {key: value}}
        """
        if section:
            if section not in self.config:
                raise KeyError(f"配置节 '{section}' 不存在")
            return dict(self.config[section])
        else:
            return {s: dict(self.config[s]) for s in self.config.sections()}

# 使用示例
if __name__ == "__main__":
    cfg = BaseConfig("../config/prod.ini")
    # print(cfg)
    nihai_section = cfg.get_config("xxproject_ft_defaults")  # 单个节 dict
    # all_config = cfg.get_config()  # 整个配置 dict
    # print(all_config,)
    print(nihai_section,)

