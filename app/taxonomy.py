"""Taxonomy for the trash recognition system.

Two layers are described here:

1. ``CLASS_MAP`` - the fine-grained classes the detection model was trained on
   (material types from the public *GARBAGE CLASSIFICATION 3* dataset), each
   mapped to one of the four categories of China's national waste sorting
   standard (GB/T 19095-2019).
2. ``KNOWLEDGE`` - a curated lookup table of everyday items with their national
   category and disposal notes.  It powers the "常见物品速查" panel and is used
   for the categories the detector itself does not cover yet.
"""

from __future__ import annotations

CATEGORIES = {
    "recyclable": {
        "cn": "可回收物",
        "en": "Recyclable",
        "color": "#1e88e5",
        "soft": "#e3f2fd",
        "desc": "适宜回收利用和资源化利用的生活废弃物",
    },
    "hazardous": {
        "cn": "有害垃圾",
        "en": "Hazardous",
        "color": "#e53935",
        "soft": "#ffebee",
        "desc": "对人体健康或自然环境造成直接或潜在危害的废弃物",
    },
    "kitchen": {
        "cn": "厨余垃圾",
        "en": "Food waste",
        "color": "#43a047",
        "soft": "#e8f5e9",
        "desc": "易腐烂的、含有机质的生活废弃物（湿垃圾）",
    },
    "other": {
        "cn": "其他垃圾",
        "en": "Residual",
        "color": "#607d8b",
        "soft": "#eceff1",
        "desc": "除以上三类之外的生活废弃物（干垃圾）",
    },
}

CATEGORY_ORDER = ["recyclable", "hazardous", "kitchen", "other"]

# ---------------------------------------------------------------------------
# Detection model classes -> national category
# ---------------------------------------------------------------------------
CLASS_MAP = {
    "biodegradable": {
        "cn": "生物可降解物",
        "hint": "果皮、菜叶、剩饭等易腐烂的有机物",
        "category": "kitchen",
    },
    "cardboard": {
        "cn": "纸板 / 纸箱",
        "hint": "快递纸箱、瓦楞纸板、包装纸盒",
        "category": "recyclable",
    },
    "glass": {
        "cn": "玻璃",
        "hint": "玻璃瓶、玻璃罐、碎玻璃器皿",
        "category": "recyclable",
    },
    "metal": {
        "cn": "金属",
        "hint": "易拉罐、金属罐、铁盒、金属餐具",
        "category": "recyclable",
    },
    "paper": {
        "cn": "纸张",
        "hint": "报纸、书刊、打印纸、广告单",
        "category": "recyclable",
    },
    "plastic": {
        "cn": "塑料",
        "hint": "饮料瓶、塑料包装、塑料袋、塑料容器",
        "category": "recyclable",
    },
}

# English model class order used by the trained checkpoint.
MODEL_CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]

# ---------------------------------------------------------------------------
# Everyday-item knowledge base (used by the quick lookup panel)
# ---------------------------------------------------------------------------
KNOWLEDGE = [
    # ---- 可回收物 ----
    {"name": "塑料饮料瓶", "category": "recyclable", "tip": "清空残液、压扁后投放"},
    {"name": "易拉罐", "category": "recyclable", "tip": "倒空压扁，避免划伤"},
    {"name": "玻璃瓶罐", "category": "recyclable", "tip": "轻放，破碎玻璃请包裹后投放"},
    {"name": "快递纸箱", "category": "recyclable", "tip": "拆胶带、压扁后投放"},
    {"name": "报纸书刊", "category": "recyclable", "tip": "保持干燥，捆扎后投放"},
    {"name": "打印纸 / 广告单", "category": "recyclable", "tip": "去除塑料封套后投放"},
    {"name": "牛奶利乐包", "category": "recyclable", "tip": "冲洗、压扁后投放"},
    {"name": "旧衣物", "category": "recyclable", "tip": "清洗干净，投旧衣回收箱"},
    {"name": "旧鞋子", "category": "recyclable", "tip": "成对捆好，投旧衣回收箱"},
    {"name": "金属餐具", "category": "recyclable", "tip": "去除食物残渣后投放"},
    {"name": "塑料玩具", "category": "recyclable", "tip": "去除电池后投放"},
    {"name": "洗发水 / 沐浴露瓶", "category": "recyclable", "tip": "用尽内容物后投放"},
    {"name": "泡沫塑料箱", "category": "recyclable", "tip": "洁净干燥的泡沫塑料可回收"},
    {"name": "硬纸板包装", "category": "recyclable", "tip": "拆开压平后投放"},
    {"name": "金属罐头盒", "category": "recyclable", "tip": "冲洗后压扁投放"},
    {"name": "玻璃杯", "category": "recyclable", "tip": "完整玻璃器皿可回收"},
    {"name": "铝箔餐盒", "category": "recyclable", "tip": "洗净油污后可回收"},
    {"name": "旧书包", "category": "recyclable", "tip": "清洗后投旧物回收点"},
    {"name": "塑料桶 / 盆", "category": "recyclable", "tip": "清空后投放"},
    {"name": "电线电缆", "category": "recyclable", "tip": "金属芯可回收，请剪断捆扎"},

    # ---- 有害垃圾 ----
    {"name": "废电池（充电电池）", "category": "hazardous", "tip": "单独收集，投有害垃圾桶"},
    {"name": "纽扣电池", "category": "hazardous", "tip": "含汞/锂，切勿投入其他垃圾"},
    {"name": "废灯管 / 节能灯", "category": "hazardous", "tip": "含汞，轻拿轻放勿破碎"},
    {"name": "过期药品及包装", "category": "hazardous", "tip": "连同包装一起投放"},
    {"name": "过期化妆品", "category": "hazardous", "tip": "连同容器投放"},
    {"name": "杀虫剂 / 农药瓶", "category": "hazardous", "tip": "密封后投有害垃圾桶"},
    {"name": "油漆桶 / 溶剂", "category": "hazardous", "tip": "残留化学品，勿倒入下水道"},
    {"name": "水银温度计", "category": "hazardous", "tip": "破碎后勿用手直接接触"},
    {"name": "废胶片 / 相纸", "category": "hazardous", "tip": "含显影化学物质"},
    {"name": "指甲油 / 洗甲水", "category": "hazardous", "tip": "含有机溶剂，密封投放"},
    {"name": "染发剂", "category": "hazardous", "tip": "含化学制剂，连同包装投放"},
    {"name": "消毒剂 / 漂白剂", "category": "hazardous", "tip": "残余液体密封后投放"},
    {"name": "废矿物油", "category": "hazardous", "tip": "装入密闭容器后投放"},
    {"name": "荧光灯管", "category": "hazardous", "tip": "含汞，属有害垃圾"},

    # ---- 厨余垃圾 ----
    {"name": "剩菜剩饭", "category": "kitchen", "tip": "沥干水分，去除包装后投放"},
    {"name": "果皮", "category": "kitchen", "tip": "西瓜皮、苹果皮等易腐垃圾"},
    {"name": "香蕉皮", "category": "kitchen", "tip": "易腐烂，属厨余垃圾"},
    {"name": "蛋壳", "category": "kitchen", "tip": "沥干后投放"},
    {"name": "菜叶 / 菜根", "category": "kitchen", "tip": "去除塑料袋后投放"},
    {"name": "鱼骨 / 小骨头", "category": "kitchen", "tip": "大棒骨属其他垃圾"},
    {"name": "茶叶渣 / 咖啡渣", "category": "kitchen", "tip": "沥干后投放"},
    {"name": "过期面包 / 米面", "category": "kitchen", "tip": "去除包装袋后投放"},
    {"name": "花卉绿植", "category": "kitchen", "tip": "去除花盆泥土等杂物"},
    {"name": "中药渣", "category": "kitchen", "tip": "沥干后投放"},
    {"name": "坚果果仁", "category": "kitchen", "tip": "果壳属其他垃圾，果仁属厨余"},

    # ---- 其他垃圾 ----
    {"name": "纸巾 / 卫生纸", "category": "other", "tip": "遇水即溶，不可回收"},
    {"name": "湿巾", "category": "other", "tip": "含化纤成分，属其他垃圾"},
    {"name": "烟头", "category": "other", "tip": "确认熄灭后投放"},
    {"name": "尿不湿 / 卫生巾", "category": "other", "tip": "卷好后投放"},
    {"name": "陶瓷碎片", "category": "other", "tip": "包裹后投放，避免划伤"},
    {"name": "一次性餐具", "category": "other", "tip": "被污染的一次性餐具属其他垃圾"},
    {"name": "保鲜膜", "category": "other", "tip": "受污染不可回收"},
    {"name": "大骨头 / 榴莲壳", "category": "other", "tip": "质地坚硬难降解，属其他垃圾"},
    {"name": "核桃壳 / 椰子壳", "category": "other", "tip": "坚硬果壳属其他垃圾"},
    {"name": "猫砂 / 宠物粪便", "category": "other", "tip": "密封后投放"},
    {"name": "干燥剂", "category": "other", "tip": "拆包后投放"},
    {"name": "创可贴 / 棉签", "category": "other", "tip": "属其他垃圾"},
    {"name": "普通口罩", "category": "other", "tip": "剪断耳带后投放"},
    {"name": "口香糖", "category": "other", "tip": "包好后投放"},
    {"name": "牙签", "category": "other", "tip": "折断后投放"},
    {"name": "一次性纸杯", "category": "other", "tip": "内壁覆膜，属其他垃圾"},
    {"name": "旧毛巾 / 抹布", "category": "other", "tip": "污染严重时属其他垃圾"},
    {"name": "灰尘 / 扫地灰", "category": "other", "tip": "装袋后投放"},
    {"name": "铅笔 / 圆珠笔", "category": "other", "tip": "复合材质，属其他垃圾"},
    {"name": "橡皮擦", "category": "other", "tip": "属其他垃圾"},
]

KNOWLEDGE_BY_CATEGORY: dict[str, list[dict]] = {c: [] for c in CATEGORY_ORDER}
for _item in KNOWLEDGE:
    KNOWLEDGE_BY_CATEGORY[_item["category"]].append(_item)


def category_of(model_class: str) -> str:
    """Map a model class name to a national category key."""
    return CLASS_MAP.get(model_class, {}).get("category", "other")


def meta_payload() -> dict:
    """Everything the front-end needs to render labels, colours and the lookup."""
    return {
        "categories": [
            {"key": k, **{f: v for f, v in CATEGORIES[k].items()}}
            for k in CATEGORY_ORDER
        ],
        "classes": [
            {
                "key": name,
                "cn": CLASS_MAP[name]["cn"],
                "hint": CLASS_MAP[name]["hint"],
                "category": CLASS_MAP[name]["category"],
                "category_cn": CATEGORIES[CLASS_MAP[name]["category"]]["cn"],
                "color": CATEGORIES[CLASS_MAP[name]["category"]]["color"],
            }
            for name in MODEL_CLASSES
        ],
        "knowledge": KNOWLEDGE,
    }
