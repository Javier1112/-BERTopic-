import os
import re
import json
from pathlib import Path
from collections import Counter

import jieba
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
import umap
import hdbscan
import numpy as np
from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer
import plotly.express as px
import plotly.graph_objects as go



# -------- 配置 --------
DATA_PATH = "cnki  205.csv"  # 默认当前目录
ENCODING = "gb18030"
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.5
NGRAM_RANGE = (1, 1)
NR_TOPICS = None  
GPU_DEVICE = "cuda:0"
KEYWORD_WEIGHT = 2
MIN_AUTO_DICT_FREQ = 2
LOCAL_BGE_DIR = Path(
    r"C:\Users\1\.cache\huggingface\hub\models--shibing624--text2vec-bge-large-chinese\snapshots\fca23e5fb65a0630c108ed6a19d2dbb5f51bd36c"
)
LOCAL_BGE_MODEL = "shibing624/text2vec-bge-large-chinese"

# 自定义词典（人工种子）
dict_a = [
    "元宇宙",
    "元宇宙图书馆",
    "图书馆元宇宙",
    "元宇宙场景",
    "元宇宙空间",
    "元宇宙生态",
    "元宇宙阅读",
    "元宇宙服务",
    "虚拟现实",
    "增强现实",
    "混合现实",
    "扩展现实",
    "沉浸式体验",
    "沉浸式服务",
    "沉浸式学习",
    "虚实融合",
    "虚实交互",
    "虚实共生",
    "虚拟世界",
    "虚拟空间",
    "数字孪生",
    "虚拟数字人",
    "数字人",
    "虚拟人",
    "区块链",
    "Web3.0",
    "物联网",
    "RFID",
    "数字藏品",
    "非同质化代币（NFT）",
    "NFT",
    "生成式人工智能",
    "生成式AI",
    "AIGC",
    "ai",
    "大模型",
    "大语言模型",
    "ChatGPT",
    "古籍活化",
    "知识流通",
    "知识交互",
    "知识交流",
    "隐形知识",
    "公共数字文化资源", 
    "资源组织", 
    "资源优化", 
    "资源建设", 
    "资源驱动",

]
dict_b = [
    "智慧图书馆",
    "智慧服务",
    "智慧空间",
    "虚拟图书馆",
    "图书馆服务",
    "服务模式",
    "服务场景",
    "服务创新",
    "图书馆空间",
    "阅读空间",
    "场景化构建",
    "未来学习中心",
    "学习中心",
    "未来教育",
    "教学支持服务",
    "阅读推广",
    "阅读推广服务",
    "知识服务",
    "知识组织",
    "用户体验",
    "用户需求",
    "图书馆联盟",
    "公共图书馆",
    "高校图书馆",
    "大学图书馆",
    "移动图书馆",
    "馆舍限制",
    "基层图书馆",
    "第二人生",
    "接受意愿", 
    "数字安全",  
    "虚拟仿真",  
    "数字叙事", 
    "图书馆事业",  
    "虚拟展厅",  
    "服务质量",  
    "后疫情时代",
    "多源信息重组",
    "阅读行为",
    "本土化",
    "年度总经费",
    "古籍出版",
    "研究团队",
    "知识图谱",
    "进展与前瞻",

]
dict_c = [
    "公共国家文化数字化战略",
    "国家文化数字化战略",
    "国家文化数字化",
    "公共数字文化资源",
    "公共文化服务",
    "古籍数字化",
    "数字资源建设",
    "数字人文",
    "敏捷治理",
    "数字治理",
    "文旅融合",
    "版权",
    "合理使用",
    "文化记忆",
    "数字记忆",
    "个体记忆",
    "家族记忆",
    "场域记忆",
    "记忆数字化",
    "特殊群体",
    "长期保存",
    "演化特征",
    "实用场景", 
    "无障碍服务", 
    "沉浸式服务 ", 
    "服务转型 ", 
    "智慧服务 ", 
    "空间建设", 
    "融贯式空间", 
    "场域交互", 
    "图像生成技术", 
    "MR技术",
    "当地文化", 
    "文化知识场馆", 
    "公共文化机构", 
    "文化新路径",
    "价值共创", 
    "价值与路径", 
    "价值链", 
    "价值意蕴",
]
COMPOUND_TERMS = [
    "智慧图书馆服务",
    "用户交互",
    "学习空间",
    "图情领域",
    "信息素养",
    "阅读推广服务",
    "创客空间",
    "公共空间",
    "虚拟空间",
    "图书馆元宇宙空间",
    "元宇宙图书馆空间",
    "空间服务",
    "红色阅读推广",
    "寓教于阅",
    "以阅促教",
    "红色教育",
    "全民阅读",
    "主题报告",
    "新生产力",
    "二十大",
    "新质生产力",
    "下一代互联网",
    "共享空间",
    "多模态",
    "知识交互",
    "交互空间",
    "虚实相融",
    "智慧服务",
    "知识服务",
    "总分馆制",
    "阅读素养",
    "具身阅读",
    "身份认证",
    "深度阅读",
    "元宇宙阅读",
    "资源管理",
    "权益管理",
    "自主知识体系",
    "深度阅读",
    "数字资源建设",
    "服务领域",
    "知识流通",
    "物理融合",
    "文献资源",
    "信息服务",
    "行为研究",
    "信息资源建设",
    "记忆机构",
    "数字记忆",
    "游戏化",
    "LDA模型",
    "文化遗产",
    "数字化遗产",
    "参考文献",
    "数字安全",
    "数据安全",
    "古籍修复",
    "古籍推广",
    "古籍资源",
]
BASE_USER_DICT = dict_a + dict_b + dict_c + COMPOUND_TERMS

# 同义词映射/转换
synonym_groups = {
    "虚拟现实": ["VR", "vr", "virtual reality", "虚拟现实", "虚拟"],
    "增强现实": ["AR", "ar", "augmented reality", "增强现实"],
    "混合现实": ["MR", "MR技术","mr", "mixed reality", "混合现实"],
    "扩展现实": ["XR", "xr", "extended reality", "扩展现实", "延展现实"],
    "生成式人工智能": ["ChatGPT", "生成式", "AI", "ai", "人工智能","AIGC", "aigc", "生成式AI", "生成式人工智能", "大模型", "大语言模型", "chatgpt", "gpt"],
    "Web3.0": ["Web3", "web3", "Web 3.0", "Web3.0"],
    "区块链": ["blockchain", "区块链"],
    "数字藏品": ["nft", "非同质化代币（NFT）", "数字藏品", "NFT", "NFT"],
    "虚拟数字人": ["虚拟数字人", "数字人", "虚拟人"],
    "元宇宙图书馆": ["元宇宙图书馆", "图书馆元宇宙", "元宇宙中的图书馆"],
    "沉浸式体验": ["沉浸", "沉浸式", "沉浸式体验", "沉浸式服务"],
    "未来学习中心": ["未来学习中心", "学习中心"],
    "阅读推广": ["阅读推广", "图书馆 阅读推广", "阅读推广服务", "推广"],
    "公共文化服务": ["公共 文化", "公共文化服务"],
    "高校图书馆": ["高校图书馆", "大学图书馆", "高校"],
    "虚拟图书馆": ["元宇宙 高校图书馆", "元宇宙 大学图书馆", "变革 元宇宙"],
    "智慧服务": ["智慧服务 元宇宙", "智慧服务", "高校图书馆 智慧服务"],
    "高校图书馆": ["高校图书馆", "大学图书馆"],
    "混合现实": ["混合现实 技术", "混合现实"],
    "智慧图书馆": ["元宇宙 智慧图书馆", "智慧图书馆"],
    "未来学习中心": ["图书馆 未来学习中心", "未来学习中心"],
    "公共图书馆": ["用户 公共图书馆", "公共图书馆"],
    "第二人生图书馆": ["第二人生", "第二人生图书馆"],
    "游戏化元素": ["元素"],
    "具身感知": ["具身"],
    "后疫情时代": ["疫情"],
    "法律法规": ["法律"],
    "安全": ["数字安全"],
    "虚实共生": ["共生"],
    "科技赋能": ["科技"],
    "运行模式": ["运行"],
    "古籍出版": ["出版"],
    "采纳度": ["采纳", "接受"],
    "数智化": ["数智"],
    "信息素养教育": ["素养", "信息素养"],
    "十四五时期": ["时期", "十四五"],
    "嵌入式": ["嵌入"],
    "数字包容": ["包容"],
    "馆员队伍": ["馆员"],
    "读者": ["用户", "读者"],
    "红色文化": ["红色"],
    "3D技术": ["3d"],
    "红色文化": ["红色"],
    "数实融合": ["数实"],
    "IoT场景化": ["iot"],
    "具身感知": ["感知"],
    "行为意向": ["意向"],
    "图书馆形象": ["形象"],
    "智慧服务": ["智慧", "智慧图书馆服务"],
    "空间": ["图书馆空间"],
    "文旅": ["旅游", "文旅"],
    "读者服务": ["用户服务"],
    "阅读需求": ["需求"],
    "读者交互": ["用户交互"],
    "图书馆转型": ["图书馆事业"],
    "边缘群体": ["边缘"],

}

# 停用/泛化学术词
generic_stopwords = set(
    """
    研究 分析 探讨 讨论 构建 建立 机制 模式 框架 体系 路径 对策 策略 建议 启示 优化 提升 促进 值得 bertopic
    推动 影响 作用 现状 问题 挑战 机遇 趋势 发展 创新 实践 应用 评价 比较 综述 实证 案例 lda 应用领域 同时 知识 演化
    设计 实现 方法 模型 视角 理论 基于 通过 针对 提出 采用 表明 认为 指出 为例 本文 本研究 文中
    结果 结论 目的 意义 过程 引言 参考文献 基金项目 作者单位 关键词 摘要 新兴 积极 赛道 主题 论文 研究热点
    环境 驱动 意愿 因素 热点 公共 cssci 最终 述评 显著 可以 美国 及时 各类 结果表明 上海 企业
    已有 处理 源于 两种 科研 人类 二十年 一定 在于 报告 随着 成熟 正式 可能 首先 运行 馆长 成为 提高 如何
    自身 观点 cnki 年度 必要性 学者 对于 关于 以及 需要 三个 四个 三大 进行 展开 寻求 包括 之间 十大 分为 更名 然而 世界 深入探讨 塑造 持续
    几个 质量 图书馆学 北京理工大学 高等教育 另一方面 学科 重点 运行机制 研究成果 结构方程模型 sem
    信息资源管理 图情 学术 决策 教育部 产物 新一轮 时间 边界 运营 适应 更好 开发 价值 概念 要素
    搭建 研讨 政府 媒体 合理 从而 第一 上线 分布式 元宇宙 图书馆 学习 教育 技术 地区 高校
    胜任 利用 民族 转化 书屋 农家 强化 内外 多层 循环 第三 哈佛 燕京 书库 信息 原则 生产 下载量
    促教 高质量 一流大学 现代化 论坛 引领 一级 想象 文明 相关 美国图书馆 医学院校 规则 调查 美国大学
    4lis lis 转向 工作 中国特色 西青区 带来 交流 结构 内容 五大 领域 全面 天津市
    入深 意蕴 理路 向度 方面 进一步 现有 提供 运作 现象学 意向 场景建构 关系 展望 议题 原理 扎根 与物 天堂 机构
    未来 赋能 时代 理想 具象 主体 管理 中国 构成 变革 逻辑 衍变 情报 图书 影响力 阶段
    研讨会 方向 突破 认证 能够 did 行为 前沿 数字 服务 图情领域 行业 全新 系统 三元 范式 外语类 指南 标准规范 围绕 家藏 本书 智识
    元宇宙图书馆 智慧图书馆 公共图书馆 高校图书馆 开放 读者 功能定位 科学 重要 我国
    具有 基础 主要 结合 存在 作为 参考 文献 探索 体验 智见 特藏 杨继东
    推进 梳理 能力 重构 面临 开展 实施 认知 理念 打造 参与 支撑 加强 关注 当前 支持 角度 总结 发挥 保障 维度 以期 拓展 探究 核心 目标 思路 关键 挖掘 最后 完善 优势 阐述 发现 思考
    社会 生态 功能 现实 架构 共享 多元 新型 运行模式 保护 形态 信息技术 升级 互联网 互动 战略 增强 传播 实现路径 调研 关联 协同 基本 借鉴 国内外 背景 变化 助力 形成 数智时代 发展路径 层面 合作
    发展趋势 网络 深度 一种 认识 解决 此基础 整合 演进 载体 运用 中心 深入 融入 进程 重视 业务 有效 内在 服务平台 引入 实体 产生 业态 阐释 信息服务 协作 论述 人文 属性 有助于 培养 出现 进而 体现 创造
    明确 落地 国家 应对 国内 物理 聚焦 旨在 以此 组织 特色 揭示 传统 困境 分析法 教学 诸多 借助 不同 走向 归纳 规划 出发 革新 对象 思维 相应 制度 更加 建构 分别 转变 不断 涉及 面向 之一 厘清 重塑 以下
    加快 什么 呈现 指导 进路 角色 效能 依托 布局 其中 明晰 经历 职能 经济 使用 潜在 剖析 整体 层次 访谈 多重 规范 产品 全球 本质 典型 回顾 注重 契机 不足 依据 培育 动态 创建 双向 体制 丰富 这些 传承 顶层 强国 局限 探析
    制定 组成 研发 再造 其次 根据 供给 动力 选择 快速 社区 识别 验证 跨界 形式 水平 多种 进展 学界 基本特征 指引 介绍 导向 情况 加速 情感 我们 咨询 特性 代表 普惠 成果 方案 保存 法律法规 辅助教学 使命 迈向 定义 事业 思想 
    得以 产业 深化 加大 必要条件 巨大 潜力 分类 五个 内容分析 坚持 辨析 超越 面向未来 整理 现状及 工具 为了 正向 以人为本 效率 拓宽 把握 态势 统一 两个 人才队伍 延伸 评估 历史 浪潮 要求 经验 创作 不仅 传递 三种 加工 历程 
    上述 组成部分 演变 意见 受众 解析 期待 途径 引导 范围 扩展 资源管理 专业 群体 任务 新一代 初步 逐渐 引发 研究型 信息化 档案 集中 队伍 核心技术 关键技术 修复 辅助 条件 确定 规避 因此 共识 焦点 充分 改善 流程 应当 遵循 
    处于 论证 可行性 具体 融通 连接 适应性 本身 实际 行动 路线 这一 切入点 改变 一系列 转换 手段 研判 原有 重新 进入 反思 可知 正在 前景 图景 赋予 解读 项目 革命 活动 健康 混合 变量 内核 计算 软件 主导 强大 强调 契合 标准 
    矩阵 配置 有用 双重 扩大 入口 定制 新形态 职业 四大 联动 有机 内源 一体 交叉 无限 化发展 演化特征 学术研究 情报学 期刊 大学 改革 监管 哲学 与时俱进             
    """ 
    .strip()
    .split()
)
# 只停掉单词，不影响复合短语
generic_stopwords.update({"建设", "文章", "类型", "方式", "体系", "特点", "特征", "研究", "视域", "lam", "5w1h", "负责", "及其", "一流", "目前", "国外", "院校", "专家", "移动", "内涵", "集成", "不变", "长期", "特殊"})

# ========= 主题中文标签（底层 Topic） =========
TOPIC_LABELS = {
    0:  "元宇宙图书馆基础理论与场景构建",
    1:  "生成式AI与智慧图书馆服务",
    2:  "元宇宙视域下的智慧图书馆生态重塑",
    3:  "高校图书馆元宇宙教学支持与空间创新",
    4:  "虚拟数字人与沉浸式技术应用",
    5:  "元宇宙时代的图书馆知识重组与资源建设",
    6:  "元宇宙教育应用与数字记忆工程",
    7:  "未来学习中心与图书馆空间再造",
    8:  "元宇宙环境下的沉浸式阅读推广",
    9:  "沉浸式文旅空间构建与隐性知识交流",
    10: "古籍数字化活化与版权保护",
    11: "虚实融合空间的治理规则与伦理风险",
    12: "高校图书馆高质量发展与数字孪生赋能",
    13: "国家文化数字化战略与“剧场化”服务",
    14: "社会教育与移动图书馆",
    15: "NFT数字藏品与馆藏建设",
    16: "文化遗产保护与无障碍智慧服务",
    -1: "元宇宙阅读的用户感知与行为意愿研究",
}

# ========= 上层门类分组（8 个大主题） =========
TOPIC_GROUPS = {
    "A. 生成式AI与新质生产力":      [2],
    "B. 数实融合与沉浸式智慧空间":      [5, 6, 14],
    "C. 元宇宙情境下的具身阅读与价值共创":      [7, 0],
    "D. 图书馆转型与未来学习中心治理":        [4, 12, -1],
    "E. 数字包容与无障碍服务":    [3, 15], 
    "F. 文化遗产与古籍资源数字化":        [9, 8],
    "G. 虚拟数字人与多模态交互":    [1, 10],
    "H. 版权伦理与安全风险":    [11, 13],
}

MANUAL_GROUP_WORDS = {
    "A. 生成式AI与新质生产力": ['生成式人工智能', '新质生产力', '自主知识体系', '数据', '科技赋能'],
    "B. 数实融合与沉浸式智慧空间": ['数实融合', '智慧空间', '沉浸式体验', '场景', '虚拟现实'],
    "C. 元宇宙情境下的具身阅读与价值共创": ["阅读推广", "具身阅读", "深度阅读", "价值共创", "人机融合"],
    "D. 图书馆转型与未来学习中心治理": ['图书馆转型', '知识服务', '未来学习中心', '治理', '敏捷治理'],
    "E. 数字包容与无障碍服务": ['数字包容', '无障碍服务', '弱势群体', '边缘群体', '国家文化数字化战略'],
    "F. 文化遗产与古籍资源数字化": ['数字藏品', '文化数字化', '数字记忆', '区块链', 'mr'],
    "G. 虚拟数字人与多模态交互": ['虚拟数字人', '虚拟现实', '3d技术', '图书馆形象', '虚实融生'],
    "H. 版权伦理与安全风险": ['版权', '合理使用', '风险', '红色文化', '公共文化机构'],
}

# 方便映射：topic id -> 门类名
TOPIC_TO_GROUP = {
    tid: group_name
    for group_name, tids in TOPIC_GROUPS.items()
    for tid in tids
}

HTML_ENTITY_PATTERN = re.compile(r"&nbsp;?", flags=re.IGNORECASE)
PUNCT_NUMERIC_PATTERN = re.compile(r"^[\d\W_]+$")
DIGIT_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
PAGE_PATTERN = re.compile(r"第\s*\d+\s*页")
KEYWORD_SPLIT_PATTERN = re.compile(r"[;；，,]")

NOISE_PATTERNS = [
    r"<[^>]+>",
    r"\[目的\]",
    r"\[方法\]",
    r"\[结论\]",
    r"[【】\[\]（）\(\)<>《》〈〉]",
]

METADATA_PATTERNS = [
    r"doi\s*[:：]\s*\S+",
    r"作者简介[:：][^。；;\n]*",
    r"基金项目[:：][^。；;\n]*",
    r"收稿日期[:：][^。；;\n]*",
    r"中图分类号[:：][^。；;\n]*",
    r"文章编号[:：][^。；;\n]*",
]


def to_half_width(text: str) -> str:
    """全角转半角，保留空格。"""
    result = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            result.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        else:
            result.append(ch)
    return "".join(result)


def strip_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def clean_text(text: str) -> str:
    text = text or ""
    text = strip_html_tags(text)
    text = HTML_ENTITY_PATTERN.sub(" ", text)
    text = to_half_width(text)
    text = text.lower()

    for pattern in NOISE_PATTERNS + METADATA_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)

    text = PAGE_PATTERN.sub(" ", text)
    text = YEAR_PATTERN.sub(" ", text)
    text = DIGIT_PATTERN.sub(" ", text)
    text = re.sub(r"[;；/|]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_variant_map() -> dict:
    mapping = {}
    for canon, variants in synonym_groups.items():
        for v in variants:
            mapping[v.lower()] = canon
    return mapping


variant_map = build_variant_map()


def normalize_tokens(tokens):
    normalized = []
    for t in tokens:
        key = t.lower()
        normalized.append(variant_map.get(key, t))
    return normalized


def keep_token(token: str) -> bool:
    if not token or len(token.strip()) <= 1:
        return False
    if token in generic_stopwords:
        return False
    if PUNCT_NUMERIC_PATTERN.match(token):
        return False
    if DIGIT_PATTERN.fullmatch(token):
        return False
    return True


def tokenize(text: str):
    tokens = jieba.lcut(text)
    tokens = normalize_tokens(tokens)
    tokens = [t for t in tokens if keep_token(t)]
    return tokens


def save_word_frequency(docs: list, top_n: int = 300, path: str = "outputs/word_freq_top300.csv"):
    """统计分词结果的全局词频并写入 CSV。"""
    counter = Counter()
    for doc in docs:
        counter.update(doc.split())
    top_items = counter.most_common(top_n)
    os.makedirs(Path(path).parent, exist_ok=True)
    pd.DataFrame(top_items, columns=["Word", "Frequency"]).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def clean_keyword_item(keyword: str) -> str:
    keyword = keyword or ""
    keyword = strip_html_tags(keyword)
    keyword = HTML_ENTITY_PATTERN.sub(" ", keyword)
    keyword = to_half_width(keyword).lower()
    keyword = re.sub(r"\s+", "", keyword)
    keyword = re.sub(r"[()（）\[\]]", " ", keyword)
    keyword = re.sub(r"[;；/|]", " ", keyword)
    keyword = re.sub(r"\s+", " ", keyword)
    return keyword.strip()


def is_keyword_noise(keyword: str) -> bool:
    if not keyword or len(keyword) < 2:
        return True
    if keyword in generic_stopwords:
        return True
    if DIGIT_PATTERN.fullmatch(keyword):
        return True
    if re.fullmatch(r"[a-z]+", keyword) and keyword not in variant_map:
        return True
    return False


def extract_keywords_from_df(df: pd.DataFrame) -> set:
    if "Keyword-关键词" not in df.columns:
        return set()

    freq = Counter()
    for raw in df["Keyword-关键词"].fillna(""):
        for kw in KEYWORD_SPLIT_PATTERN.split(str(raw)):
            cleaned = clean_keyword_item(kw)
            if not cleaned or is_keyword_noise(cleaned):
                continue
            freq[cleaned] += 1
    return {kw for kw, count in freq.items() if count >= MIN_AUTO_DICT_FREQ}


def build_user_dictionary(df: pd.DataFrame) -> list:
    auto_keywords = extract_keywords_from_df(df)
    merged = list(dict.fromkeys(BASE_USER_DICT + sorted(auto_keywords)))
    return merged


def add_user_words(words: list):
    for w in words:
        jieba.add_word(w)


def preprocess_row(row: pd.Series) -> str:
    title = str(row.get("Title-题名", ""))
    keywords = str(row.get("Keyword-关键词", ""))
    summary = str(row.get("Summary-摘要", ""))

    pieces = [title, keywords] + [keywords] * (KEYWORD_WEIGHT - 1) + [summary]
    merged = " ".join(clean_text(p) for p in pieces if p)
    tokens = tokenize(merged)
    return " ".join(tokens)


def load_dataframe(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=ENCODING)
    df = df.rename(columns=lambda c: c.strip())
    cols = ["Title-题名", "Keyword-关键词", "Summary-摘要"]
    for c in cols:
        if c in df.columns:
            df[c] = df[c].fillna("")
    return df


def load_docs(df: pd.DataFrame):
    docs = df.apply(preprocess_row, axis=1).tolist()
    raw_titles = df.get("Title-题名", [""] * len(df))
    return docs, list(raw_titles)


def build_group_word_scores(topic_model: BERTopic, top_n: int = 10) -> pd.DataFrame:
    """按 Group 聚合主题词权重，输出每组前 top_n 词。"""
    topics_dict = topic_model.get_topics()
    topic_info = topic_model.get_topic_info()[["Topic", "Count"]]
    rows = []
    for group, tids in TOPIC_GROUPS.items():
        counter = Counter()
        valid_tids = []
        for tid in tids:
            if tid not in topics_dict:
                continue
            valid_tids.append(tid)
            for word, weight in topics_dict[tid]:
                counter[word] += weight
        n = len(valid_tids) or 1
        for w in list(counter.keys()):
            counter[w] /= n
        for rank, (w, weight) in enumerate(counter.most_common(top_n), start=1):
            rows.append(
                {
                    "Group": group,
                    "Word": w,
                    "Weight": weight,
                    "Rank": rank,
                    "Topic_Count_Sum": topic_info[topic_info["Topic"].isin(tids)]["Count"].sum(),
                }
            )
    return pd.DataFrame(rows)


def build_group_intertopic_map(topic_model: BERTopic) -> pd.DataFrame:
    """将 c-TF-IDF 向量按 Group 平均并用 UMAP 降维，返回二维坐标。"""
    topic_info = topic_model.get_topic_info()[["Topic", "Count"]]
    topic_order = topic_info["Topic"].tolist()
    topic_idx = {tid: i for i, tid in enumerate(topic_order)}
    ctfidf = topic_model.c_tf_idf_.toarray()

    group_vectors = []
    group_labels = []
    group_counts = []
    for group, tids in TOPIC_GROUPS.items():
        idxs = [topic_idx[tid] for tid in tids if tid in topic_idx]
        if not idxs:
            continue
        vec = ctfidf[idxs].mean(axis=0)
        group_vectors.append(vec)
        group_labels.append(group)
        group_counts.append(topic_info[topic_info["Topic"].isin(tids)]["Count"].sum())

    if len(group_vectors) == 0:
        return pd.DataFrame(columns=["Group", "x", "y", "Count"])
    if len(group_vectors) == 1:
        return pd.DataFrame(
            [{"Group": group_labels[0], "x": 0.0, "y": 0.0, "Count": group_counts[0]}]
        )

    n_neighbors = max(2, min(5, len(group_vectors) - 1))
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    coords = reducer.fit_transform(np.vstack(group_vectors))
    df = pd.DataFrame(coords, columns=["x", "y"])
    df["Group"] = group_labels
    df["Count"] = group_counts
    return df[["Group", "x", "y", "Count"]]


def get_embedding_model():
    try:
        if (LOCAL_BGE_DIR / "model.safetensors").exists():
            # 直接加载本地 GPU 权重，避免重复下载
            return SentenceTransformer(str(LOCAL_BGE_DIR), device=GPU_DEVICE)
        return SentenceTransformer(LOCAL_BGE_MODEL, device=GPU_DEVICE, cache_folder=str(LOCAL_BGE_DIR))
    except Exception:
        # 轻量回退，避免下载失败时中断
        return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu")


def main():
    df = load_dataframe(DATA_PATH)
    user_dict = build_user_dictionary(df)
    add_user_words(user_dict)

    docs, titles = load_docs(df)
    save_word_frequency(docs, top_n=300)
 
    vectorizer = CountVectorizer(
        tokenizer=lambda x: x.split(),
        preprocessor=lambda x: x,
        token_pattern=None,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        ngram_range=NGRAM_RANGE,
    )

    umap_model = umap.UMAP(
        n_components=5,
        n_neighbors=15,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=6, # x 篇文献就可以算一个簇
        min_samples=1,
        metric="euclidean",
        cluster_selection_method="leaf",
        prediction_data=True,
    )

    ctfidf_model = ClassTfidfTransformer(
        bm25_weighting=True,  
        reduce_frequent_words=True,  
    )

    topic_model = BERTopic(
        embedding_model=get_embedding_model(),
        vectorizer_model=vectorizer,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        ctfidf_model=ctfidf_model,
        representation_model=MaximalMarginalRelevance(diversity=0.75),
        calculate_probabilities=True,
        verbose=True,
        nr_topics=None,
    )

    topics, probs = topic_model.fit_transform(docs)

    # 1) Optional topic reduction (currently skipped)
    # if isinstance(NR_TOPICS, int) or NR_TOPICS == "auto":
    #     topic_model = topic_model.reduce_topics(docs=docs, nr_topics=NR_TOPICS)

    topics = np.asarray(topic_model.topics_)
    probs = np.asarray(topic_model.probabilities_)

    # 2) Print distribution once to tune threshold
    mask_assigned = topics != -1
    mask_outlier = topics == -1

    max_prob_assigned = probs[mask_assigned].max(axis=1)
    print(
        "assigned docs max prob quantiles:",
        np.percentile(max_prob_assigned, [10, 25, 50, 75]),
    )
    if mask_outlier.any():
        max_prob_outlier = probs[mask_outlier].max(axis=1)
        print(
            "outlier docs max prob quantiles:",
            np.percentile(max_prob_outlier, [10, 25, 50, 75]),
        )
    else:
        print("outlier docs max prob quantiles: none (no -1 topics)")

    # 3) Pull one round of -1 with probabilities
    threshold = 0.10
    new_topics = topic_model.reduce_outliers(
        docs,
        topics,
        probabilities=probs,
        strategy="probabilities",
        threshold=threshold,
    )
    topic_model.update_topics(docs, topics=new_topics)

    # 4) After this, do not change topics; only export/visualize
    topics = np.asarray(topic_model.topics_)
    probs = np.asarray(topic_model.probabilities_)

    os.makedirs("outputs", exist_ok=True)

    # ---- 基础样式：从默认主题图中提取 ----
    base_bar_fig = topic_model.visualize_barchart(top_n_topics=8, n_words=5)
    BAR_TEMPLATE = base_bar_fig.layout.template
    BAR_COLORWAY = base_bar_fig.layout.colorway
    BAR_FONT = base_bar_fig.layout.font
    BAR_MARGIN = base_bar_fig.layout.margin
    BAR_BARGAP = base_bar_fig.layout.bargap

    base_topic_fig = topic_model.visualize_topics()
    SCATTER_TEMPLATE = base_topic_fig.layout.template
    SCATTER_FONT = base_topic_fig.layout.font
    SCATTER_MARGIN = base_topic_fig.layout.margin
    SCATTER_XAXIS = base_topic_fig.layout.xaxis
    SCATTER_YAXIS = base_topic_fig.layout.yaxis
    SCATTER_MARKER = base_topic_fig.data[0].marker if base_topic_fig.data else None

    # ---- 4.1 主题级信息带中文名 & 上层门类 ----
    topic_info = topic_model.get_topic_info()
    topic_info["Label_CN"] = topic_info["Topic"].map(TOPIC_LABELS)
    topic_info["Group"] = topic_info["Topic"].map(TOPIC_TO_GROUP).fillna("未分组")
    topic_info.to_csv("outputs/topic_info_labeled.csv", index=False, encoding="utf-8-sig")

    topic_info[["Topic", "Count", "Name", "Representation"]].to_csv(
        "outputs/topic_info.csv", index=False, encoding="utf-8-sig"
    )

    # ---- 4.2 词级 top words（前 5 个）----
    top_words_rows = []
    for topic_id, words in topic_model.get_topics().items():
        for rank, (w, weight) in enumerate(words[:5], start=1):
            top_words_rows.append(
                {
                    "Topic": topic_id,
                    "Topic_Label": TOPIC_LABELS.get(topic_id, f"Topic {topic_id}"),
                    "Group": TOPIC_TO_GROUP.get(topic_id, "未分组"),
                    "Rank": rank,
                    "Word": w,
                    "Weight": weight,
                }
            )
    pd.DataFrame(top_words_rows).to_csv(
        "outputs/topic_top_words_labeled.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---- 4.2.1 Group 级词权重：先算候选，再按人工词覆盖/回退 ----
    group_word_scores_full = build_group_word_scores(topic_model, top_n=50)
    group_word_scores_full.to_csv(
        "outputs/group_topic_word_scores_full.csv",
        index=False,
        encoding="utf-8-sig",
    )

    manual_rows = []
    for group, manual_list in MANUAL_GROUP_WORDS.items():
        sub = group_word_scores_full[group_word_scores_full["Group"] == group]
        topic_count_sum = sub["Topic_Count_Sum"].iloc[0] if not sub.empty else 0
        # 只取前 5 个人工词，缺失则用最高权重词补齐
        wanted = manual_list[:5]
        used_words = set()
        fallback_iter = (
            sub.sort_values("Weight", ascending=False)["Word"].tolist() if not sub.empty else []
        )

        def pick_fallback():
            for w in fallback_iter:
                if w not in used_words:
                    used_words.add(w)
                    weight_val = float(sub.loc[sub["Word"] == w, "Weight"].iloc[0])
                    return w, weight_val
            return None, 1e-6

        for rank, w in enumerate(wanted, start=1):
            if not sub.empty and w in sub["Word"].values:
                weight_val = float(sub.loc[sub["Word"] == w, "Weight"].iloc[0])
                used_words.add(w)
                out_word = w
            else:
                fb_word, fb_weight = pick_fallback()
                out_word = fb_word or w
                weight_val = fb_weight
            manual_rows.append(
                {
                    "Group": group,
                    "Word": out_word,
                    "Weight": weight_val,
                    "Rank": rank,
                    "Topic_Count_Sum": topic_count_sum,
                }
            )

    group_word_scores = pd.DataFrame(manual_rows)
    group_word_scores.to_csv(
        "outputs/group_topic_word_scores.csv", index=False, encoding="utf-8-sig"
    )

    def wrap_title(text: str, max_len: int = 12) -> str:
        parts = []
        cur = ""
        for ch in text:
            cur += ch
            if len(cur) >= max_len:
                parts.append(cur)
                cur = ""
        if cur:
            parts.append(cur)
        return "<br>".join(parts)

    if not group_word_scores.empty:
        # 按 Group + Rank 排好，方便后面取
        df_plot = group_word_scores.sort_values(
            ["Group", "Rank"], ascending=[True, True]
        )

        # 1）按 TOPIC_GROUPS 的顺序拿 8 个大主题名字
        groups = list(TOPIC_GROUPS.keys())

        # 2）克隆一份 topic 词图，作为“组图模板”
        group_fig = go.Figure(base_bar_fig)  # 样式、颜色全部保留

        # 3）用每个 Group 的 top5 词，替换对应 trace 的 x/y
        for i, group in enumerate(groups):
            if i >= len(group_fig.data):
                break  # 防止 trace 数不够
            sub = df_plot[df_plot["Group"] == group]
            sub = sub.sort_values("Rank")

            trace = group_fig.data[i]
            trace.x = sub["Weight"].values
            trace.y = sub["Word"].values
            trace.name = group  # legend 中显示 Group 名

        # 4）把每个小面板标题从“Topic 0/1/…”改成 Group 名（单行显示）
        for i, group in enumerate(groups):
            if i < len(group_fig.layout.annotations):
                group_fig.layout.annotations[i].text = group
                group_fig.layout.annotations[i].showarrow = False

        # 5）优化显示：标题、边距、文字不遮挡，最大值放在上方；刻度水平
        group_fig.update_layout(
            title_text="Topic Word Scores",
            margin=dict(l=140, r=80, t=90, b=60),
            uniformtext_minsize=10,
            uniformtext_mode="hide",
            bargap=BAR_BARGAP,
        )
        group_fig.update_annotations(font=dict(size=11))
        group_fig.update_yaxes(categoryorder="total ascending", automargin=True, tickangle=0)
        group_fig.update_xaxes(
            tickangle=0,
            showline=False,
            mirror=False,
            zeroline=False,   # 去掉零线，避免底部刻度挤占空间
            showgrid=False,   # 去掉网格，减弱刻度干扰
            ticklen=4,
            nticks=3,         # 控制刻度数量，尽量只显示 3 个刻度
        )
        group_fig.write_html("outputs/group_topic_word_scores.html")

    # ---- 4.2.2 Group 间距离可视化数据 ----
    group_map_df = build_group_intertopic_map(topic_model)
    group_map_df.to_csv("outputs/group_intertopic_distance_map.csv", index=False, encoding="utf-8-sig")
    if not group_map_df.empty and len(group_map_df) > 1:
        fig = px.scatter(
            group_map_df,
            x="x",
            y="y",
            size="Count",
            text="Group",
            hover_data=["Count"],
            title="Group Intertopic Distance Map",
            template=SCATTER_TEMPLATE,
        )
        fig.update_layout(
            font=SCATTER_FONT,
            margin=SCATTER_MARGIN,
            xaxis=SCATTER_XAXIS,
            yaxis=SCATTER_YAXIS,
            showlegend=False,
        )
        if SCATTER_MARKER:
            fig.update_traces(marker=SCATTER_MARKER)
        fig.update_traces(textposition="top center")
        fig.write_html("outputs/group_intertopic_distance_map.html")

    # ---- 4.3 文献级：每篇文献对应 Topic + Label + Group ----
    doc_df = pd.DataFrame(
        {
            "Title": titles,
            "Doc": docs,
            "Topic": topics,
        }
    )
    doc_df["Topic_Label"] = doc_df["Topic"].map(TOPIC_LABELS)
    doc_df["Group"] = doc_df["Topic"].map(TOPIC_TO_GROUP).fillna("未分组")
    doc_df.to_csv("outputs/doc_topic_group.csv", index=False, encoding="utf-8-sig")

    # ---- 4.4 Representative docs ----
    rep = topic_model.get_representative_docs()
    rep_out = []
    for tid, docs_list in rep.items():
        for d in docs_list[:5]:
            rep_out.append(
                {
                    "Topic": tid,
                    "Topic_Label": TOPIC_LABELS.get(tid, f"Topic {tid}"),
                    "Group": TOPIC_TO_GROUP.get(tid, "未分组"),
                    "Doc": d,
                }
            )
    with open("outputs/topic_representative_docs.jsonl", "w", encoding="utf-8") as f:
        for row in rep_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- 4.5 可视化 ----
    base_topic_fig.write_html("outputs/intertopic_distance_map.html")
    topic_model.visualize_heatmap().write_html("outputs/similarity_heatmap.html")
    topic_model.visualize_hierarchy().write_html("outputs/topic_hierarchy.html")
    base_bar_fig.write_html("outputs/topic_word_scores.html")

    print("Done. See outputs/ for topic_info, top words, representative docs, and HTML visualizations.")


if __name__ == "__main__":
    main()
