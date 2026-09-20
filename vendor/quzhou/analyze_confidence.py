#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分析伪标签数据置信度分布"""

import pickle
import numpy as np
from collections import defaultdict

# 加载数据
with open('../3中间结果/pretrain_data.pkl', 'rb') as f:
    data = pickle.load(f)

labels = data['data']
n = len(labels)
print(f'总样本数: {n}')

# 置信度分布
confidences = [d['confidence'] for d in labels]
conf_arr = np.array(confidences)

print(f'\n置信度统计:')
print(f'  最小值: {np.min(conf_arr):.4f}')
print(f'  最大值: {np.max(conf_arr):.4f}')
print(f'  均值: {np.mean(conf_arr):.4f}')
print(f'  中位数: {np.median(conf_arr):.4f}')
print(f'  标准差: {np.std(conf_arr):.4f}')

# 各阈值下的样本数
print(f'\n不同置信度阈值下的样本保留率:')
for thresh in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
    count = np.sum(conf_arr >= thresh)
    ratio = count / n * 100
    print(f'  >= {thresh:.2f}: {count}条 ({ratio:.1f}%)')

# 按区域统计
print(f'\n按区域统计样本数和置信度:')
region_conf = defaultdict(list)
for d in labels:
    region_conf[d.get('region', 'A')].append(d['confidence'])

for region in ['A', 'B', 'C', 'D', 'E']:
    if region in region_conf:
        arr = np.array(region_conf[region])
        print(f'  {region}区: 样本数={len(arr)}, 均值={np.mean(arr):.4f}, 中位数={np.median(arr):.4f}')