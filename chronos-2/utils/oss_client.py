import oss2
import io
import warnings
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

class OSSClient:
    def __init__(self, config: dict,bucket_name:str=None, ):
        """
        oss 客户端：
        - 支持外部传入配置 dict；
        - 支持自动从 BaseConfig 读取。
        """

        self.access_key_id = config['access_key_id']
        self.access_key_secret = config['access_key_secret']
        self.endpoint = config['endpoint']
        self._exist_bucket(bucket_name, config)
        self._init_bucket()


    def _exist_bucket(self,bucket_name,config):
        """
        判断是否指定bucket_name，如果未指定，连接将报错
        如果指定了，优先选取传入的bucket_name，其次选用配置文件里的bucket_name（项目上生产的时候需要配置完整的配置条件）
        :param bucket_name:
        :param config:
        :return:
        """
        if not bucket_name and not config.get('bucket_name'):
            raise ValueError("未指定数据库!!! 请完善信息!")
        if bucket_name:
            self.bucket_name=bucket_name
        else:
            self.bucket_name = config.get('bucket_name')


    def _init_bucket(self):
        """
        初始化连接
        """
        try:
            auth = oss2.Auth(self.access_key_id, self.access_key_secret)
            self.bucket = oss2.Bucket(auth, self.endpoint, self.bucket_name)
            print("oss数据库初始化成功")
        except Exception as e:
            raise RuntimeError(f"oss数据库初始化失败: {e}")


    def get_metainfo(self, key_path):
        """
        获取文件的原始信息
        """
        stat = self.bucket.get_object_meta(key_path)
        meta_dict = {attr: getattr(stat, attr) for attr in dir(stat) if not attr.startswith('_')}
        return meta_dict


    def get_meta_size(self, key_path):
        """
        获取文件大小（单位：字节）
        """
        stat = self.bucket.get_object_meta(key_path)
        file_size = stat.content_length
        file_size = file_size / 1000
        return file_size


    def read_file(self, oss_key, file_type='parquet'):
        """
        读取指定格式文件
        :param oss_key: OSS 上的文件路径（如 'data/image1.jpg'）
        :return: 数据
        """
        data = self.download_file(oss_key)
        if file_type == 'text':
            return data.decode('utf-8')
        elif file_type == 'csv':
            try:
                return pd.read_csv(io.BytesIO(data), encoding='utf8')
            except Exception as e:
                print("csv文件读取失败，尝试使用gbk编码")
                return pd.read_csv(io.BytesIO(data), encoding='gbk')
        elif file_type == 'image':
            from PIL import Image
            return Image.open(io.BytesIO(data)).convert("RGB")
        elif file_type == 'xlsx':
            return pd.read_excel(io.BytesIO(data), engine='openpyxl')
        elif file_type == 'parquet':
            return pd.read_parquet(io.BytesIO(data), engine='pyarrow')
        else:
            return data  # 默认返回原始二进制


    def read_parquet_in_chunks(self, oss_key, chunk_size=100000):
        import pyarrow.parquet as pq
        import tempfile

        data = self.download_file(oss_key)

        fd, tmp_path = tempfile.mkstemp()
        try:
            with os.fdopen(fd, 'wb') as tmp:
                tmp.write(data)

            # 读取整个 parquet 文件为 pyarrow.Table
            parquet_file = pq.ParquetFile(tmp_path)
            table = parquet_file.read()  # 先读入为 Arrow Table
            num_rows = table.num_rows

            for start in range(0, num_rows, chunk_size):
                end = min(start + chunk_size, num_rows)
                yield table.slice(start, end - start).to_pandas()

            del parquet_file
        finally:
            try:
                os.remove(tmp_path)
            except PermissionError:
                import time
                time.sleep(1)
                os.remove(tmp_path)


    def read_parquet_in_chunks_v2(self, oss_key, chunk_size=100000):
        import pyarrow.parquet as pq
        import pyarrow as pa
        import tempfile

        data = self.download_file(oss_key)

        fd, tmp_path = tempfile.mkstemp()
        try:
            with os.fdopen(fd, 'wb') as tmp:
                tmp.write(data)

            parquet_file = pq.ParquetFile(tmp_path)

            for batch in parquet_file.iter_batches(batch_size=chunk_size):
                yield pa.Table.from_batches([batch]).to_pandas()
        finally:
            try:
                os.remove(tmp_path)
            except PermissionError:
                import time
                time.sleep(1)
                os.remove(tmp_path)


    def download_file(self, oss_key):
        """
        下载 OSS 文件内容（返回为二进制）
        :param oss_key: OSS 上的文件路径（如 'data/image1.jpg'）
        :return: 二进制数据
        """
        obj = self.bucket.get_object(oss_key)
        return obj.read()


    def download_local(self, oss_key, local_path=None):
        """
        下载 OSS 文件内容（返回为二进制），并可选保存到本地
        :param oss_key: OSS 上的文件路径（如 'data/image1.jpg'）
        :param local_path: 本地保存路径（如 'downloads/image1.jpg'），默认不保存
        :return: 二进制数据
        """
        obj = self.bucket.get_object(oss_key)
        data = obj.read()

        if local_path:
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            with open(local_path, 'wb') as f:
                f.write(data)


    def upload_file(self, local_path, oss_key):
        """
        上传本地文件到 OSS
        :param local_path: 本地文件路径 (如'data/readme.txt')
        :param oss_key: OSS 上的目标路径 (如'ods/data/readme.txt')
        """
        with open(local_path, 'rb') as f:
            self.bucket.put_object(oss_key, f)


    def upload_data(self, df, oss_key, file_format='parquet', engine='pyarrow'):
        """
        将 DataFrame 以指定格式上传到 OSS（内存写入，无需本地文件）
        :param df: pandas.DataFrame 数据
        :param oss_key: 上传到 OSS 的对象名（如'ods/data/readme.parquet'或'ods/data/readme.csv'）
        :param file_format: 文件格式，支持 'parquet' 或 'csv'，默认 'parquet'
        :param engine: parquet 引擎，默认使用 'pyarrow'，仅当 file_format 为 'parquet' 时生效
        """
        if file_format == 'parquet':
            buffer = io.BytesIO()
            df.to_parquet(buffer, index=False, engine=engine)
            self.bucket.put_object(oss_key, buffer)
        elif file_format == 'csv':
            str_buffer = io.StringIO()
            df.to_csv(str_buffer, index=False)
            buffer = io.BytesIO(str_buffer.getvalue().encode('utf-8'))
            self.bucket.put_object(oss_key, buffer)
        else:
            raise ValueError("file_format 必须是 'parquet' 或 'csv'")


    def upload_data_by_tempfile(self, df: pd.DataFrame, oss_key_path: str,file_type="csv", engine="pyarrow"):
        import tempfile
        # print(f"开始写入临时文件，共 {len(df)} 行数据")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
            with open(tmp_file.name, 'w', encoding='utf-8') as f:
                f.write(','.join(df.columns) + '\n')
                for _, row in tqdm(df.iterrows(), total=len(df)):
                    f.write(','.join(map(str, row.values)) + '\n')
            tmp_file.flush()
            self.bucket.put_object_from_file(oss_key_path, tmp_file.name)
            print(f"上传完成：{oss_key_path},共 {len(df)} 行数据")

        os.remove(tmp_file.name)
        # print("临时文件删除完成")


    def list_files(self, prefix=""):
        """
        获取指定前缀的文件列表
        :param prefix: 文件前缀，如 'images/'，默认为空
        :return: 文件名列表
        """
        file_list=[obj.key for obj in oss2.ObjectIterator(self.bucket, prefix=prefix)]
        return file_list


    def _get_all_directories_recursive(self, prefix="", delimiter="/") -> list[str]:
        """
        内部方法：递归获取所有目录
        """
        all_directories = []

        def _recursive_list(current_prefix):
            result = self.bucket.list_objects(prefix=current_prefix, delimiter=delimiter)

            for dir_prefix in result.prefix_list:
                all_directories.append(dir_prefix)
                _recursive_list(dir_prefix)

        _recursive_list(prefix)
        return all_directories


    def get_leaf_directories_with_files(self, prefix="", delimiter="/") -> list[str]:
        """
        获取包含实际文件的最终目录
        :param prefix: 起始目录前缀
        :param delimiter: 目录分隔符
        :return: 包含文件的叶子目录列表
        """
        leaf_dirs = []
        all_dirs = self._get_all_directories_recursive(prefix, delimiter)

        for dir_path in all_dirs:
            if any(d.startswith(dir_path) and d != dir_path for d in all_dirs):
                continue
            has_real_files = False
            for obj in oss2.ObjectIterator(self.bucket, prefix=dir_path):
                if not obj.key.endswith(delimiter):
                    has_real_files = True
                    break

            if has_real_files:
                leaf_dirs.append(dir_path)

        return leaf_dirs


    def list_directories(self, prefix="", delimiter="/") -> list[str]:
        """
        获取指定前缀下的所有目录层级
        :param prefix: 目录前缀，如 'images/'，默认为空
        :param delimiter: 目录分隔符，默认为 '/'
        :return: 目录路径列表
        """
        directories = []

        # 使用 delimiter 来获取目录结构
        result = self.bucket.list_objects(prefix=prefix, delimiter=delimiter)

        # 获取所有子目录
        for directory_prefix in result.prefix_list:
            directories.append(directory_prefix)

        return directories


    def get_directory_tree(self, prefix="", delimiter="/") -> dict:
        """
        递归获取目录树结构
        :param prefix: 起始目录前缀
        :param delimiter: 目录分隔符
        :return: 目录树字典结构
        """
        directory_tree = {}

        # 获取当前目录下的直接子目录
        sub_dirs = self.list_directories(prefix, delimiter)

        for dir_path in sub_dirs:
            # 递归获取子目录的目录树
            dir_name = dir_path.replace(prefix, "").rstrip(delimiter)
            directory_tree[dir_name] = self.get_directory_tree(dir_path, delimiter)

        return directory_tree







if __name__ == "__main__":
    from pathlib import Path
    import sys, os

    CURRENT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = CURRENT_DIR.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils.loader_config import BaseConfig

    cfg = BaseConfig('prod.ini')
    config = cfg.get_config('oss_access')

    # 初始化OSS客户端
    oss_client = OSSClient(config)
    xx=oss_client.list_files('test/wh_rl')
    print(xx)

    # # 1. 获取指定目录下的直接子目录
    # directories = oss_client.list_directories("ods/山西现货数据/")
    # print("直接子目录:", directories)

    # # 2. 获取目录树结构
    # directory_tree = oss_client.get_directory_tree("ods/山西现货数据/")
    # print("目录树结构:", directory_tree)
    #
    # # 3. 获取所有目录路径（递归）
    # all_dirs = oss_client.list_directories("ods/山西现货数据/")
    # print("所有目录路径:", all_dirs)
    #
    # # 方法：获取包含文件的目录
    # leaf_dirs_with_files = oss_client.get_leaf_directories_with_files("ods/山西现货数据/")
    # print("包含文件的目录:", leaf_dirs_with_files)

    # xxx=oss_client.get_metainfo("config/prod.ini")
    # print("11111",xxx)

