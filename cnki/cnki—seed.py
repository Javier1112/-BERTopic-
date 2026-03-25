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


# -------- 配置 --------
DATA_PATH = "cnki  205.csv"  # 默认当前目录
ENCODING = "gb18030"
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.5
NGRAM_RANGE = (1, 1)
NR_TOPICS = 15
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
    "生成式人工智能",
    "生成式AI",
    "AIGC",
    "ai",
    "大模型",
    "大语言模型",
    "ChatGPT",
    "古籍活化",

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
    "空间服务",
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
    "文化数字化",
    "公共数字文化资源",
    "公共文化服务",
    "古籍数字化",
    "数字资源建设",
    "数字人文",
    "敏捷治理",
    "数字治理",
    "公共文化服务",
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



]
BASE_USER_DICT = dict_a + dict_b + dict_c + COMPOUND_TERMS

# 同义词映射/转换
synonym_groups = {
    "虚拟现实": ["VR", "vr", "virtual reality", "虚拟现实"],
    "增强现实": ["AR", "ar", "augmented reality", "增强现实"],
    "混合现实": ["MR", "mr", "mixed reality", "混合现实"],
    "扩展现实": ["XR", "xr", "extended reality", "扩展现实", "延展现实"],
    "人工智能": ["AI", "ai", "人工智能"],
    "生成式人工智能": ["AIGC", "aigc", "生成式AI", "生成式人工智能", "大模型", "大语言模型", "chatgpt", "生成"],
    "Web3.0": ["Web3", "web3", "Web 3.0", "Web3.0"],
    "区块链": ["blockchain", "区块链"],
    "数字藏品（NFT）": ["NFT", "nft", "非同质化代币", "数字藏品"],
    "虚拟数字人": ["虚拟数字人", "数字人", "虚拟人"],
    "元宇宙图书馆": ["元宇宙图书馆", "图书馆元宇宙", "元宇宙中的图书馆"],
    "沉浸式体验": ["沉浸", "沉浸式体验", "沉浸式服务"],
    "未来学习中心": ["未来学习中心", "学习中心"],
    "ChatGPT": ["gpt", "chatgpt"],
    "阅读推广": ["阅读推广", "图书馆 阅读推广", "阅读推广服务", "推广"],
    "公共文化服务": ["公共 文化", "公共文化服务"],
    "高校图书馆": ["高校图书馆", "大学图书馆", "高校"],
    "虚拟图书馆": ["元宇宙 高校图书馆", "元宇宙 大学图书馆", "变革 元宇宙"],
    "智慧服务": ["智慧服务 元宇宙", "智慧服务", "高校图书馆 智慧服务"],
    "高校图书馆": ["高校图书馆", "大学图书馆"],
    "混合现实技术": ["混合现实 技术", "混合现实"],
    "智慧图书馆": ["元宇宙 智慧图书馆", "智慧图书馆"],
    "未来学习中心": ["图书馆 未来学习中心", "未来学习中心"],
    "公共图书馆": ["用户 公共图书馆", "公共图书馆"],
    "游戏化元素": ["元素"],
    "具身阅读": ["具身"],
    "后疫情时代": ["疫情"],
    "法律法规": ["法律"],
    "安全": ["数字安全"],
    "虚实共生": ["共生"],
    "科技赋能": ["科技"],
    "运行模式": ["运行"],
    "古籍出版": ["出版"],
    "采纳度": ["采纳", "接受"],
    "数智化": ["数智"],
    "信息素养": ["素养"],
    "十四五时期": ["时期"],
    "嵌入式": ["嵌入"],
    "数字包容": ["包容"],
    "馆员队伍": ["馆员"],

}

# 停用/泛化学术词
generic_stopwords = set(
    """
    研究 分析 探讨 讨论 构建 建立 机制 模式 框架 体系 路径 对策 策略 建议 启示 优化 提升 促进 值得 bertopic
    推动 影响 作用 现状 问题 挑战 机遇 趋势 发展 创新 实践 应用 评价 比较 综述 实证 案例
    设计 实现 方法 模型 视角 理论 基于 通过 针对 提出 采用 表明 认为 指出 为例 本文 本研究 文中
    结果 结论 目的 意义 过程 引言 参考文献 基金项目 作者单位 关键词 摘要 新兴 积极 赛道 主题 论文 研究热点 
    环境 驱动 意愿 因素 热点 公共 cssci 最终 述评 显著 可以 美国 及时 各类 结果表明 上海 企业
    已有 处理 源于 两种 科研 人类 二十年 一定 在于 报告 随着 成熟 正式 可能 首先 运行 馆长 成为 提高 如何
    自身 观点 cnki 年度 必要性 学者 对于 关于 以及 需要 三个 四个 三大 进行 展开 寻求 包括 之间 十大 分为 更名 然而 世界 深入探讨 塑造 持续
    几个 质量   
    """
    .strip()
    .split()
)
# 只停掉单词，不影响复合短语
generic_stopwords.update({"建设", "文章", "类型", "方式", "体系", "特点", "特征", "研究", "视域", "lam", "5w1h", "负责", "及其", "一流", "目前", "国外", "院校", "专家", "移动", "内涵", "集成", "不变", "长期", "特殊"})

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
        n_components=15,
        n_neighbors=15,
        min_dist=0.25,
        metric="cosine",
        random_state=42,
    )

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=2, # x 篇文献就可以算一个簇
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

    topic_model = topic_model.reduce_topics(docs=docs, nr_topics=NR_TOPICS)
    topics = topic_model.topics_
    probs = topic_model.probabilities_
    mask_assigned = topics != -1
    max_prob_assigned = probs[mask_assigned].max(axis=1)

    # 看一下分位数（可选，第一次跑可以打印看看分布）
    print("max_prob quantiles:",
          np.percentile(max_prob_assigned, [10, 25, 50, 75]))

    # 用“有归属文献”最大概率的 10% 分位数当阈值（保守一点）
    threshold = 0.10   # 建议 0.05~0.15 之间先试 0.10
    print("manual threshold for reassigning noise:", threshold)

    n_reassigned = 0
    for i, t in enumerate(topics):
        if t == -1:
            # 这篇 -1 文献，对哪个主题的概率最高？
            best_topic = int(probs[i].argmax())
            best_prob = float(probs[i][best_topic])

            # 如果最高概率超过阈值，就把它归到该主题
            if best_prob >= threshold:
                topics[i] = best_topic
                n_reassigned += 1

    print(f"Reassigned {n_reassigned} docs from -1 to real topics.")

    # 把修改后的结果写回模型对象，后面 get_topic_info / 可视化都会用到
    topic_model.topics_ = topics
    topic_model.probabilities_ = probs
    
    os.makedirs("outputs", exist_ok=True)
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv("outputs/topic_info.csv", index=False, encoding="utf-8-sig")
    # Top words（前 5 个）
    top_words_rows = []
    for topic_id, words in topic_model.get_topics().items():
        for rank, (w, weight) in enumerate(words[:5], start=1):
            top_words_rows.append({"Topic": topic_id, "Rank": rank, "Word": w, "Weight": weight})
    pd.DataFrame(top_words_rows).to_csv("outputs/topic_top_words.csv", index=False, encoding="utf-8-sig")

    # Representative docs（每主题最多 5 条）
    rep = topic_model.get_representative_docs()
    rep_out = []
    for tid, docs_list in rep.items():
        for d in docs_list[:5]:
            rep_out.append({"Topic": tid, "Doc": d})
    with open("outputs/topic_representative_docs.jsonl", "w", encoding="utf-8") as f:
        for row in rep_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 可视化
    topic_model.visualize_topics().write_html("outputs/intertopic_distance_map.html")
    topic_model.visualize_heatmap().write_html("outputs/similarity_heatmap.html")
    topic_model.visualize_hierarchy().write_html("outputs/topic_hierarchy.html")
    topic_model.visualize_barchart(top_n_topics=NR_TOPICS, n_words=5).write_html("outputs/topic_word_scores.html")

    print("Done. See outputs/ for topic_info, top words, representative docs, and HTML visualizations.")


if __name__ == "__main__":
    main()
