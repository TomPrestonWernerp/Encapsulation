#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
正确计算各微站点距离雷达的距离和方位角

坐标系说明：
- 雷达角度范围：-90° ~ 270°，顺时针增加
- 地理角度范围：0° ~ 360°，顺时针增加
- 偏航角：雷达0°对应地理252°
- 转换公式：地理方位角 = (雷达角度 + 252) % 360
"""
import math

# 雷达位置
RADAR_LON = 118.905271
RADAR_LAT = 28.894573
YAW_ANGLE = 252  # 偏航角

# 微站点信息 (站点名称, 经度, 纬度)
STATIONS = [
    ('01兆和化工', 118.8490872, 28.91113686),
    ('02元立金属制品', 118.8443236, 28.90521588),
    ('03康鹏化学', 118.8523219, 28.90515956),
    ('04硅宝化工', 118.8606422, 28.90368702),
    ('05浙大衢州研究院', 118.8482128, 28.90517833),
    ('07胡涂硅科技', 118.8531526, 28.89467512),
    ('10衢州英特高分子材料', 118.8538213, 28.91168001),
    ('12建橙新材', 118.8510854, 28.89367165),
    ('14华友钴新材料', 118.8624066, 28.86968238),
    ('15杭氧气体', 118.8565008, 28.90277373),
    ('16智造新城管委会', 118.8943678, 28.94170506),
    ('17豪邦化工', 118.8617204, 28.90704649),
    ('19建华南杭药业', 118.8547896, 28.90823203),
    ('20城市森林公园', 118.8832237, 28.91948792),
]


def haversine_distance(lon1, lat1, lon2, lat2):
    """
    使用Haversine公式计算两点间距离(km)
    """
    R = 6371.0  # 地球半径 km

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

    return R * c


def calculate_geo_azimuth(lon1, lat1, lon2, lat2):
    """
    计算从点1到点2的地理方位角(0-360°)
    正北为0°，顺时针增加
    """
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlon = math.radians(lon2 - lon1)

    # 方位角计算
    x = math.sin(dlon) * math.cos(lat2_rad)
    y = math.cos(lat1_rad) * math.sin(lat2_rad) - math.sin(lat1_rad) * math.cos(lat2_rad) * math.cos(dlon)

    azimuth = math.degrees(math.atan2(x, y))

    # 归一化到0-360°
    azimuth = (azimuth + 360) % 360

    return azimuth


def geo_to_radar_angle(geo_azimuth, yaw_angle=252):
    """
    地理方位角转雷达角度

    雷达角度 = 地理方位角 - 偏航角
    结果归一化到 -90° ~ 270°
    """
    radar_angle = geo_azimuth - yaw_angle

    # 归一化到 -90 ~ 270
    while radar_angle > 270:
        radar_angle -= 360
    while radar_angle < -90:
        radar_angle += 360

    return radar_angle


print("=" * 100)
print("微站点距离和方位角计算结果")
print(f"雷达位置: 经度={RADAR_LON}, 纬度={RADAR_LAT}")
print(f"偏航角: {YAW_ANGLE}° (雷达0°对应地理252°)")
print("=" * 100)

# 验证转换关系
print("\n转换关系验证:")
print(f"  雷达0° → 地理{(0 + YAW_ANGLE) % 360}° (应为252°)")
print(f"  雷达90° → 地理{(90 + YAW_ANGLE) % 360}° (应为342°)")
print(f"  雷达180° → 地理{(180 + YAW_ANGLE) % 360}° (应为72°)")
print(f"  雷达270°(-90°) → 地理{(270 + YAW_ANGLE) % 360}° (应为162°)")

print("\n" + "-" * 100)
print(f"{'站点名称':<25} {'经度':<12} {'纬度':<12} {'距离(km)':<10} {'地理方位角':<12} {'雷达角度':<12}")
print("-" * 100)

results = []
for name, lon, lat in STATIONS:
    distance = haversine_distance(RADAR_LON, RADAR_LAT, lon, lat)
    geo_azimuth = calculate_geo_azimuth(RADAR_LON, RADAR_LAT, lon, lat)
    radar_angle = geo_to_radar_angle(geo_azimuth, YAW_ANGLE)

    results.append({
        'name': name,
        'lon': lon,
        'lat': lat,
        'distance': distance,
        'geo_azimuth': geo_azimuth,
        'radar_angle': radar_angle
    })

    print(f"{name:<25} {lon:<12.7f} {lat:<12.8f} {distance:<10.3f} {geo_azimuth:<12.1f} {radar_angle:<12.1f}")

# 输出Markdown表格格式
print("\n" + "=" * 100)
print("Markdown表格格式:")
print("=" * 100)
print("\n|位置|经度|纬度|平台名字|距雷达距离(km)|雷达方位角(°)|地理方位角(°)|")
print("|---|---|---|---|---|---|---|")
for r in results:
    print(f"|{'公司' if r['name'].startswith(('01', '02', '03', '04', '05', '07', '10', '12', '14', '15', '17', '19')) else '管理站/办公楼'}|{r['lon']}|{r['lat']}|{r['name']}|{r['distance']:.3f}|{r['radar_angle']:.1f}|{r['geo_azimuth']:.1f}|")

# 输出config.py格式
print("\n" + "=" * 100)
print("config.py 配置代码")
print("=" * 100)

print("\nMICROSTATIONS = {")
for r in results:
    print(f"    '{r['name']}': {{")
    print(f"        'distance': {r['distance']:.3f},")
    print(f"        'azimuth': {r['radar_angle']:.1f},")
    print(f"        'geo_azimuth': {r['geo_azimuth']:.1f},")
    print(f"        'sector_width': 15.0,")
    print(f"        'type': 'train',")
    print(f"        'region': '{chr(ord('A') + results.index(r))}',")
    print(f"        'data_file': '{r['name']}.xlsx',")
    print(f"        'lon': {r['lon']},")
    print(f"        'lat': {r['lat']},")
    print("    },")
print("}")