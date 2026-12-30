import time
import warnings
import pandas as pd
from iotdb.table_session import TableSession, TableSessionConfig
from iotdb.table_session_pool import TableSessionPool, TableSessionPoolConfig
import threading

warnings.filterwarnings("ignore")


class IotdbClient:
    _instance = None
    _lock = threading.Lock()
    _initialized = False

    def __new__(cls,  config: dict,database: str = None, time_zone="UTC+8"):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(IotdbClient, cls).__new__(cls)
        return cls._instance

    def __init__(self, config: dict ,database: str = None,  time_zone="UTC+8"):
        # 防止重复初始化
        if self._initialized:
            return

        self.time_zone = time_zone
        self.host = config["host"]
        self.port = config["port"]
        self.username = config["user"]
        self.password = config["password"]
        self._exist_database(database, config)
        self._init_session_pool()

        self._initialized = True  # 标记为已初始化

    def _exist_database(self,database,config):
        """
        判断是否指定数据库，如果未指定，后面请求的时候指定表明即可，否则需要指定{db}.{table}
        如果指定了，优先选取传入的数据库，其次选用配置文件里的数据库（项目上生产的时候需要配置完整的配置条件）
        :param database:
        :param config:
        :return:
        """
        if not database and not config.get('database'):
            print("请注意：未指定数据库!!! 操作数据时需要传入完整的库表位置!")
        if database:
            self.database=database
        else:
            self.database = config.get('database')


    def _init_session(self):
        """
        初始化连接
        """
        try:
            node_urls = [f"{self.host}:{self.port}"]
            session_config = TableSessionConfig(
                node_urls=node_urls,
                username=self.username,
                password=self.password,
                time_zone=self.time_zone,
                database=self.database,
            )
            self.session = TableSession(session_config)
            print("IoTDB会话初始化成功")
        except Exception as e:
            raise RuntimeError(f"IoTDB会话初始化失败: {e}")


    def _init_session_pool(self, max_pool_size=5, fetch_size=2048, wait_timeout_in_ms=180000):
        try:
            NODE_URLS = [f"{self.host}:{self.port}"]
            config = TableSessionPoolConfig(
                node_urls=NODE_URLS,
                username=self.username,
                password=self.password,
                database=self.database,
                max_pool_size=max_pool_size,
                fetch_size=fetch_size,
                wait_timeout_in_ms=wait_timeout_in_ms,
            )
            self.session_pool = TableSessionPool(config)
            print(f"IoTDB 连接池初始化成功 → {self.database}")
        except Exception as e:
            raise RuntimeError(f"IoTDB 连接池初始化失败: {e}")

    def create_database(self, database_name):
        """
        创建数据库
        """
        session = None
        query = f"CREATE DATABASE {database_name}"
        try:
            session = self.session_pool.get_session()
            session.execute_non_query_statement(query)
            print(f"数据库 {database_name} 创建成功")
        except Exception as e:
            print(f"数据库 {database_name} 创建失败: {e}")
            raise
        finally:
            # 释放 session 回连接池
            if session:
                session.close()


    def create_table(self, query, table_name=None):
        """
        创建表
        :param table_name: 表名
        :param schema: 字典 {列名: 数据类型}，支持的数据类型如: INT32, FLOAT, DOUBLE, TEXT, BOOLEAN
        """
        session = None
        try:
            session = self.session_pool.get_session()
            session.execute_non_query_statement(query)
            print(f"表 {table_name} 创建成功")
        except Exception as e:
            print(f"表 {table_name} 创建失败: {e}")
            raise
        finally:
            # 释放 session 回连接池
            if session:
                session.close()


    def use_database(self, database: str):
        """
        切换数据库
        """
        session=None
        try:
            query=f"use {database}"
            session = self.session_pool.get_session()
            session.execute_non_query_statement(query)
            print(f"切换到数据库：{database}")
            return self
        except Exception as e:
            print(f"切换数据库失败: {e}")
            raise
        finally:
            # 释放 session 回连接池
            if session:
                session.close()
                


    def execute_query(self, query: str, timeout_ms: int = 180000, max_retry: int = 3):
        for attempt in range(1, max_retry + 1):
            start = time.time()
            session = None
            try:
                # 从连接池拿一个 session
                session = self.session_pool.get_session()
                with session.execute_query_statement(query, timeout_in_ms=timeout_ms) as result:
                    return result.todf()
            except Exception as e:
                cost_ms = int((time.time() - start) * 1000)
                is_timeout = "timeout" in str(e).lower()

                if is_timeout:
                    print(f" {attempt}/{max_retry} timeout ({cost_ms}ms),try again")
                    if attempt == max_retry:
                        raise RuntimeError(f"SQL query timed out after {max_retry} attempts") from e
                    time.sleep(0.5)
                    continue

                raise RuntimeError(f"SQL query failed (non-timeout exception) \nSQL:\n{query}") from e
            finally:
                # 释放 session 回连接池
                if session:
                    session.close()
                    


    def execute_non_query(self, query: str):
        """
        删除插入等操作使用非查询语句
        """
        session=None
        try:
            session = self.session_pool.get_session()
            session.execute_non_query_statement(query)
            print(f"非查询语句执行成功")
        except Exception as e:
            # print(f"执行失败: {e}\nSQL: {sql}")
            print(f"非查询语句执行失败: {e}")
        finally:
            # 释放 session 回连接池
            if session:
                session.close()
                


    def insert_data(self, query):
        """
        插入数据
        """
        session=None
        try:
            session = self.session_pool.get_session()
            session.execute_non_query_statement(query)
            print("数据插入成功")
        except Exception as e:
            print(f"数据插入失败：{e}")
        finally:
            # 释放 session 回连接池
            if session:
                session.close()
                


    def add_columns(self, table_name:str,cols:list,col_type:str="FLOAT"):
        """
        自动增加列
        table_name: str 表名
        cols:新增列名：list
        """
        for col in cols:
            safe_col = col.strip().replace(" ", "_")
            session=None
            try:
                session = self.session_pool.get_session()
                session.execute_non_query_statement(f"ALTER TABLE {table_name} ADD COLUMN {safe_col} {col_type}")
                print(f"新增列成功: {safe_col}")
            except Exception as e:
                if "already exists" in str(e) or "duplicate" in str(e).lower():
                    print(f"ℹ️ 列已存在: {safe_col}")
                else:
                    print(f"增加列失败: {safe_col}, 错误: {e}")
            finally:
                # 释放 session 回连接池
                if session:
                    session.close()
                    


    def read_data_by_columns(self, table_name, columns, start_time=0, batch_size=10000, timeout_ms: int = 180000):
        """
        按照columns进行查询读取：防止一次性读取过大数据量
        """
        all_data = []
        while True:
            query = f"""
                    SELECT {columns} FROM {table_name}
                    WHERE time > {start_time}
                    ORDER BY time LIMIT {batch_size}
                """
            # with self.session.execute_query_statement(query, timeout_in_ms=300000) as result:
            #     df = result.todf()
            df = self.execute_query(query,timeout_ms)
            if df.empty:
                break
            all_data.append(df)
            start_time = df["time"].iloc[-1]
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return pd.DataFrame()


    def fetch_data_by_chunk(self, sql: str, chunk_size: int = 100000,timeout_ms=180000):
        """
        根据传入的 SQL 查询语句读取数据，分批加载，避免查询超时。

        param sql: 完整 SQL 查询语句
        param chunk_size: 每批最大行数，默认 10000
        return: pandas.DataFrame
        """
        all_data = []
        offset = 0

        while True:
            # 拼接 LIMIT 和 OFFSET 实现分批
            paged_sql = f"{sql} LIMIT {chunk_size} OFFSET {offset}"
            df = self.execute_query(paged_sql,timeout_ms=timeout_ms)
            if df.empty:
                break

            all_data.append(df)
            offset += len(df)  # 更新偏移量

        # 合并所有批次的数据
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()


    def show_databases(self,timeout_ms=180000):
        """
        查询有哪些库
        """
        return self.execute_query("SHOW DATABASES",timeout_ms=timeout_ms)


    def show_tables(self, database=None,timeout_ms=180000):
        """
        查询有哪些表
        """
        if not self.database:
            if not database:
                raise ValueError("未指定数据库")
            else:
                self.use_database(database)
        return self.execute_query("SHOW TABLES",timeout_ms=timeout_ms)


    def show_table_columns(self, table_name, database=None,timeout_ms=180000):
        """
        获取表的列名
        """
        if database:
            query = f"DESCRIBE {database}.{table_name}"
        else:
            query = f"DESCRIBE {table_name}"
        df = self.execute_query(query,timeout_ms=timeout_ms)
        if not df.empty:
            return df["ColumnName"].tolist()
        return None


    def show_table_time(self, table_name: str,timeout_ms=18000):
        """
        查询表数据开始结束时间
        """
        query = f"SELECT MAX(time) AS max_time, MIN(time) AS min_time FROM {table_name}"
        df = self.execute_query(query,timeout_ms=timeout_ms)
        if not df.empty:
            return (int(df["max_time"].iloc[0]), int(df["min_time"].iloc[0]))
        return None


    def reconnect(self):
        """自动重连"""
        if self.session:
            self.close()
        self._init_session()


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()




if __name__ == "__main__":
    from utils.loader_config import BaseConfig
    cfg = BaseConfig('dev.ini')
    config = cfg.get_config('iotdb_A800')

    # iotdb_client = IotdbClient("iotdb_test")
    # xxx=iotdb_client.get_table_time("spot_trading_ai.shanxi_data")
    # print(xxx)
    # # xxx = iotdb_client.show_databases()
    # xxx = iotdb_client.show_tables("spot_trading_ai")
    # print(xxx)


    # 查看列明
    client = IotdbClient(config)
    client.use_database(("spot_trading_ai"))
    table = "jiangsu_data"
    result = client.show_table_columns(table)
    print(result)

    # print(client.show_databases())

    # with IotdbClient(database="spot_trading") as client:
    #     # query = f"CREATE TABLE if not exists table_name (time TIMESTAMP TIME)"
    #     query = f"""
    #                 SELECT time,
    #                        point3 AS forecast_new_energy_total,
    #                        point4 AS forecast_wind_power,
    #                        point5 AS forecast_pv_power
    #                 FROM spot_trading.spot_trading_shanxi
    #                 WHERE base_path='ods/山西现货数据/新能源出力预测/'
    #             """
    #
    #     # client.create_table("coal_prices_CCTD_test", query)
    #     # client.drop_table("testtable2")
    #     df=client.execute_query(query)
    #     print(df)
