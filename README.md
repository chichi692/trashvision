# 垃圾识别系统 · TrashVision

[![license: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

一个可以在本地直接跑起来的**垃圾目标检测 + 国标四分类**系统：浏览器里上传或拍摄一张图片，
YOLO 模型会把图中的垃圾物品逐个框出来，并按《生活垃圾分类标志》（GB/T 19095-2019）
归入 **可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾** 四类，同时给出处置建议。

```
图片 ──▶ YOLO 检测器（6 类材质/物品）──▶ 类别映射 ──▶ 四分类结果 + 处置提示
                     │
                     └──▶ 前端 Canvas 画框、汇总卡片、常见物品速查
```

## 功能

- **目标检测**：一张图里多个物品分别画框，颜色即四分类颜色。
- **国标四分类**：模型类别 → 国标类别映射表，右侧四张卡片实时汇总数量。
- **两种输入**：拖拽 / 点击上传 / `Ctrl+V` 粘贴截图；也可以调用摄像头拍照识别。
- **可调参数**：置信度阈值（默认 0.25）、NMS IoU 实时可调。
- **场景提示**：一张图里检测到 5 个以上物品时，页面会提示「密集、偏小的物品容易漏检，靠近分别拍摄更准」。
- **常见物品速查**：内置 60+ 常见物品的四分类与处置提示，支持搜索与分类筛选。
- **纯本地**：模型、前端、后端都在本机运行，不上传任何图片。

## 界面预览

![首页](docs/ui-home.png)

![识别结果](docs/ui-detect.png)

![密集场景提示](docs/ui-dense.png)

多张示例图的批量识别效果：

![示例识别](docs/predictions.png)

## 目录结构

```
trashvision/
├── app/
│   ├── main.py          FastAPI 服务：/api/detect、/api/meta、/api/health
│   ├── detector.py      YOLO 推理封装（线程安全、按需加载）
│   ├── taxonomy.py      六类模型类别 → 国标四分类映射 + 常见物品知识库
│   └── static/          前端（原生 HTML/CSS/JS，无构建步骤）
├── train/
│   ├── prepare_dataset.py   COCO 标注 → YOLO 格式，分层重划分数据集
│   └── train.py             训练脚本（Ultralytics YOLO）
├── tools/               下载 / 预览等辅助脚本
├── data/
│   ├── raw/             原始压缩包
│   ├── extracted/       解压后的 COCO 数据
│   ├── dataset/         转换后的 YOLO 数据集 + data.yaml
│   └── samples/         首页示例图片
├── models/              训练产出的权重（trash_best.pt）
├── runs/                训练日志、曲线、混淆矩阵
└── run.ps1              一键启动 Web 服务
```

## 快速开始

### 0. 获取代码

```bash
git clone https://github.com/chichi692/trashvision.git
cd trashvision
```

模型权重（`models/trash_best.pt`，18 MB）已随仓库提供，**克隆下来就能直接推理，不用训练**。

### 1. 环境

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 没有 NVIDIA 显卡时把 `cu128` 换成 `cpu` 即可，推理照样能跑，训练会慢很多。

### 2. 准备数据并训练

```powershell
.\.venv\Scripts\python.exe train\prepare_dataset.py
.\.venv\Scripts\python.exe train\train.py --epochs 60 --imgsz 512 --batch 32
```

训练结束会把最佳权重复制到 `models/trash_best.pt`，并在测试集上打印 mAP。

### 3. 启动

```powershell
.\run.ps1
# 或
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000> 即可使用。

## 数据集

使用公开数据集 **GARBAGE CLASSIFICATION 3**（Roboflow Universe, CC BY 4.0，
10 464 张、74 073 个标注框），共 6 个类别：

| 模型类别 | 中文 | 国标类别 |
| --- | --- | --- |
| biodegradable | 生物可降解物 | 厨余垃圾 |
| cardboard | 纸板 / 纸箱 | 可回收物 |
| glass | 玻璃 | 可回收物 |
| metal | 金属 | 可回收物 |
| paper | 纸张 | 可回收物 |
| plastic | 塑料 | 可回收物 |

原始导出按文件名顺序切分 train/valid/test，导致各类别在三个集合里严重失衡
（测试集几乎全是 plastic/paper）。`prepare_dataset.py` 因此把三个集合合并，
再按每个样本的类别前缀做**分层随机切分**（8:1:1），得到：

| 划分 | 图片 | 标注框 |
| --- | --- | --- |
| train | 8 369 | 60 113 |
| val | 1 043 | 6 854 |
| test | 1 052 | 7 106 |

## 训练配置

| 项 | 值 |
| --- | --- |
| 模型 | YOLO11s（COCO 预训练，9.43M 参数） |
| 输入尺寸 | 416 × 416 |
| 训练策略 | 两阶段：① 20 轮，AdamW auto lr；② 从①的权重低学习率微调 25 轮（lr0=0.0003，warmup 2） |
| batch | 16 |
| 增强 | mosaic=0.5，HSV、随机翻转、平移缩放，最后 10 轮关闭 mosaic |
| 硬件 | NVIDIA RTX 4060 Laptop 8 GB（CUDA 12.8，torch 2.9.1） |
| 训练耗时 | 约 55 分钟 + 75 分钟 |

> 为什么要第二阶段：直接从 20 轮模型续训 40 轮、学习率仍为 0.001 时，验证 mAP 会先掉 11 个点再爬回来
> （实测第 1 轮 0.612 → 第 4 轮 0.504）；改用 0.0003 微调同样的数据，25 轮后稳定到 0.695。

### 结果

验证集（1 043 张）与测试集（1 052 张）上的表现：

| 指标 | val | test |
| --- | --- | --- |
| mAP@50 | **0.695** | **0.655** |
| mAP@50-95 | 0.493 | 0.471 |
| Precision | 0.735 | 0.743 |
| Recall | 0.615 | 0.567 |

测试集分类别明细：

| 类别 | 中文 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| metal | 金属 | 0.794 | 0.736 | **0.816** | 0.612 |
| glass | 玻璃 | 0.798 | 0.656 | 0.722 | 0.559 |
| paper | 纸张 | 0.713 | 0.603 | 0.676 | 0.524 |
| cardboard | 纸板 | 0.672 | 0.490 | 0.602 | 0.433 |
| plastic | 塑料 | 0.759 | 0.482 | 0.562 | 0.395 |
| biodegradable | 生物可降解物 | 0.723 | 0.438 | 0.550 | 0.305 |

推理速度：RTX 4060 上模型推理 3.2 ms，单张 416×416 端到端约 **40–50 ms**（含前后处理）。
训练曲线、混淆矩阵见 `runs/trash_v3/`，训练曲线也收录在 `docs/training-curves.png`。

### 按每图物体数分层看效果

mAP 会被「一张图里有几个物体」拉偏，所以按物体数分桶单独统计（测试集抽样 400 张、IoU 0.5、conf 0.25，
用 `tools/eval_by_count.py` 可复现）：

| 每图物体数 | 图片数 | 召回率 | 精确率 |
| --- | --- | --- | --- |
| 1 个 | 180 | **93.3%** | 81.2% |
| 2–4 个 | 112 | 78.1% | 77.1% |
| 5–9 个 | 45 | 67.8% | 74.1% |
| 10 个以上 | 63 | **43.8%** | 69.1% |

### 用户视角的准确率

用户看到的其实是「置信度最高的那个框对不对」，用 `tools/top1_accuracy.py` 统计：

| 每图物体数 | top-1 类别正确 | 类别 + 位置都正确 |
| --- | --- | --- |
| 1 个 | 91.1% | 91.1% |
| 2–4 个 | 95.5% | 91.1% |
| 5–9 个 | 93.3% | 88.9% |
| 10 个以上 | 95.2% | 82.5% |

结论：**单主体最准，物品越密越容易漏检**。原因有三个——训练集 48.5% 是单物体样本；
数据集源图只有 416×416，密集图里单个物体只剩 30–50 px；把推理分辨率提到 640/832 反而更差
（单物体召回掉到 72%/31%），因为训练分辨率就是 416，且源图没有更多细节。

对应的产品化处理：默认置信度取 0.25（比 0.35 召回更高）、检测到 5 个以上物品时给出场景提示。
要真正解决密集场景，需要 640/1024 原图重新训练，详见下文「覆盖范围与扩展」。

### 断点续训

训练中断后从 `last.pt` 继续，不会重复已完成的轮次：

```powershell
.\.venv\Scripts\python.exe train\train.py --model runs\trash\weights\last.pt --resume
```

训练结束后脚本会自动把 `best.pt` 复制成 `models/trash_best.pt`，并在测试集上打印 mAP。

## 预标注与人工校对（扩充数据集用）

拍摄一批新照片后，不必从零画框：先用现有模型预标注，再在网页里逐张改。

```powershell
# 1. 预标注（默认 conf=0.20，比正式推理宽松，宁可多框）
.\.venv\Scripts\python.exe tools\prelabel.py --src D:\photos

# 2. 打开校对页面
.\.venv\Scripts\python.exe tools\label_server.py --dir D:\photos
# 浏览器访问 http://127.0.0.1:8100
```

![预标注校对界面](docs/label-ui.png)

校对页操作：

| 操作 | 效果 |
| --- | --- |
| 拖拽空白处 | 新建框 |
| 点击框 | 选中（右侧同步高亮） |
| `Delete` | 删除选中框 |
| `1`–`6` | 修改选中框的类别 |
| `←` / `→` | 上一张 / 下一张（切换时自动保存） |
| `Ctrl+S` | 手动保存 |

产物：`<dir>/labels/*.txt`（YOLO 格式）和 `<dir>/previews/*.jpg`（带框预览）。
把图片和标签并入 `data/dataset` 后按前面的训练步骤重训即可。

一页 20 个框的图，熟练后校对约 30–40 秒，比从零标注快 3–4 倍。

## 常见问题

- **首次运行提示下载 `Arial.ttf` 失败**：绘图字体被墙。把任意 `Arial.ttf` 放到
  `%YOLO_CONFIG_DIR%\Ultralytics\` 下（本项目默认 `config/Ultralytics/`）即可。
- **`PermissionError: [WinError 5]` / 多进程报错**：受限环境里 `multiprocessing` 的命名管道不可用，
  训练脚本已通过 `compat_serialpool.py` 把线程池降级为串行，并用 `--workers 0` 启动。
- **训练很慢**：数据增强在 CPU 上单线程跑，GPU 利用率不会打满。可降低 `--imgsz`、减少 `--epochs`，
  或换到不受限的环境并加 `--workers 4`。
- **显存不够**：把 `--batch` 降到 8 / 4，或把 `--imgsz` 降到 320。

### 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

覆盖四分类映射、知识库完整性与 `/api/meta` 返回结构。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 模型是否加载、权重路径、参数量 |
| GET | `/api/meta` | 四分类定义、模型类别映射、常见物品知识库 |
| POST | `/api/detect` | `multipart/form-data`：`file` + `conf` + `iou`，返回检测框与汇总 |
| GET | `/api/samples` | 首页示例图片列表 |

`/api/detect` 返回示例：

```json
{
  "width": 416, "height": 416, "inference_ms": 21.4,
  "items": [
    {"id": 1, "class": "plastic", "class_cn": "塑料", "category": "recyclable",
     "category_cn": "可回收物", "color": "#1e88e5", "conf": 0.91,
     "box": [12.0, 88.0, 404.0, 310.0], "hint": "饮料瓶、塑料包装、塑料袋、塑料容器"}
  ],
  "summary": {"recyclable": 1, "hazardous": 0, "kitchen": 0, "other": 0},
  "count": 1
}
```

## 覆盖范围与扩展

当前检测模型覆盖 **可回收物** 与 **厨余垃圾** 两个大类（6 个材质/物品类别）。
**有害垃圾**（电池、灯管、药品等）与 **其他垃圾**（纸巾、烟头、陶瓷等）没有对应的
训练类别，因此不会出现在检测结果里——这两类通过右侧的「常见物品速查」提供判别依据。

要让模型直接识别这两类，按下面的方式扩充即可，代码无需改动：

1. 找到带 `battery` / `cigarette` / `tissue` 等类别的检测数据集（或自行标注少量图片）；
2. 把类别名加入 `train/prepare_dataset.py` 的 `CLASSES`，重新生成数据集；
3. 在 `app/taxonomy.py` 的 `CLASS_MAP` 里补上「类别 → 国标分类」的映射；
4. 重新训练，`models/trash_best.pt` 会被自动替换。

## 说明

- 数据集：[GARBAGE CLASSIFICATION 3](https://universe.roboflow.com/material-identification/garbage-classification-3)，CC BY 4.0。
- 模型：Ultralytics YOLO11。
- 本项目仅用于学习与演示，实际投放请以当地垃圾分类规定为准。
