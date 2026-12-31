# 微调注册的模型名称
experiment_name = registered_name = artifact_path = "sx-daprice-v2"
base_alias='base'  # 基模


# 地市气象权重:可设置各自的权重
wea_city_weight = {
    ("112.5492", "37.8706"): 0.09,   # 太原
    ("112.7527", "37.6870"): 0.09,   # 晋中
    ("111.0040", "35.0228"): 0.09,   # 运城
    ("111.5190", "36.0844"): 0.09,   # 临汾
    ("113.2953", "40.0970"): 0.09,   # 大同
    ("112.7342", "38.4167"): 0.09,   # 忻州
    ("112.4323", "39.3317"): 0.09,   # 朔州
    ("113.1136", "36.1911"): 0.09,   # 长治
    ("112.8516", "35.4907"): 0.09,   # 晋城
    ("113.5806", "37.8570"): 0.09,   # 阳泉
    ("111.1432", "37.5189"): 0.09,   # 吕梁
}

# # 坐标列表 (lon, lat)
# SHANXI_CITY_COORDS = [
#     {"city": "太原市", "lon": 112.549248, "lat": 37.870590},
#     {"city": "大同市", "lon": 113.295259, "lat": 40.096982},
#     {"city": "阳泉市", "lon": 113.580635, "lat": 37.857014},
#     {"city": "长治市", "lon": 113.113556, "lat": 36.191112},
#     {"city": "晋城市", "lon": 112.851586, "lat": 35.490704},
#     {"city": "朔州市", "lon": 112.432327, "lat": 39.331709},
#     {"city": "晋中市", "lon": 112.752695, "lat": 37.687024},
#     {"city": "运城市", "lon": 111.003957, "lat": 35.022778},
#     {"city": "忻州市", "lon": 112.734174, "lat": 38.416664},
#     {"city": "临汾市", "lon": 111.518976, "lat": 36.084450},
#     {"city": "吕梁市", "lon": 111.143157, "lat": 37.518875},
# ]


model_feature = {
    'feature_sys_his': [
        # 时序
        'is_workday','is_holiday',
        # D-1
        'realtime_market_load','actual_wind_solar_total','actual_wind_power','actual_pv_power',
        'actual_hydro_power','actual_wind_solar_big_14000','actual_wind_solar_big_15000',
        'actual_wind_solar_big_18000','load_rate',
        # D+3
        'system_load_forecast','forecast_total_power','day_ahead_province_total_price',
        # D+7
        'forecast_wind_power','forecast_pv_power','forecast_new_energy_total',
        'new_energy_alarm_low','forecast_wind_solar_big_18000','forecast_wind_solar_small_5000',
    ],
    'feature_wea_his': [
        # 气象
        'bg_irradiance_mean', 'bg_eightyMetersWindSpeed_mean', 'bg_oneHundredAndTwentyMetersWindSpeed_mean',
        'bg_totalCloudCover_mean', 'bg_twoMetersTemperature_mean', 'bg_humidity_mean',
        'bg_surfacePressure_mean',
    ],
    'feature_sys_fut': [
        # 时序
        'is_workday', 'is_holiday',
        # D+3
        'system_load_forecast', 'forecast_total_power', 'day_ahead_province_total_price',
        # D+7
        'forecast_wind_power', 'forecast_pv_power', 'forecast_new_energy_total',
        'new_energy_alarm_low', 'forecast_wind_solar_big_18000', 'forecast_wind_solar_small_5000',
    ],
    'feature_wea_fut': [
        # 气象
        'bg_irradiance_mean', 'bg_eightyMetersWindSpeed_mean', 'bg_oneHundredAndTwentyMetersWindSpeed_mean',
        'bg_totalCloudCover_mean', 'bg_twoMetersTemperature_mean', 'bg_humidity_mean',
        'bg_surfacePressure_mean',
    ],
}


# ===== 微调训练配置（2026-12-31 11 月周度验证任务：恢复原始超参，训练数据为 fine 中的 1–10 月） =====
# 训练数据直接读取 input_data/sx-daprice-v3/fine（其中 11/12 月数据已删除，仅保留 1–10 月）。

# 恢复原始超参：250 步、lr 5e-5；全参模型开启 dropout_rate=0.1；不启用训练期掩码。
RANDOM_SEED = 42
train_fit_params = {
    'chronos2_lora': {'num_steps': 250, 'learning_rate': 5e-5},
    'chronos2_full': {'num_steps': 250, 'learning_rate': 5e-5, 'dropout_rate': 0.1},
}


##############################################################
# test






