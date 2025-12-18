# 球体粒径估计系统 (Sphere Diameter Estimation System)

一个基于深度学习的实时球体检测和粒径分类系统，采用客户端-服务器架构，通过 WebSocket 通信进行远程推理。

## 🎯 项目概述

本系统使用 **Segment Anything Model (SAM)** 进行实例分割，结合图像处理和机器学习算法，能够：

- ✅ 从摄像头实时捕获高清图像
- ✅ 自动检测并分割图像中的球体
- ✅ 将检测到的球体分类为预定义的粒径等级 (6, 8, 10, 12, 16, 20, 25 mm)
- ✅ 统计各粒径等级的球体数量
- ✅ 生成可视化结果图并保存到服务器
- ✅ 支持 GPU 加速推理 (CUDA)

## 📋 系统架构

```
┌─────────────────────┐         WebSocket          ┌──────────────────────┐
│  Atlas 客户端       │◄────────────────────────►  │  推理服务器          │
│  (client.py)        │    (图像 / 检测结果)       │  (main.py)           │
│                     │                            │                      │
│ - 摄像头采集        │                            │ - SAM 模型推理       │
│ - 1920x1080 高清    │                            │ - 图像处理           │
│ - 周期发送图像      │                            │ - 结果保存           │
└─────────────────────┘                            └──────────────────────┘
```

## 🚀 快速开始

### 前置要求

- **Python 3.8+**
- **CUDA 11.0+** (可选，用于 GPU 加速)
- 有效的摄像头设备

### 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install opencv-python numpy torch torchvision scikit-learn websockets segment-anything
```

### 下载模型

下载 SAM 预训练模型权重并放置在项目根目录：

```bash
# SAM ViT-B 模型 (约 375 MB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

确保文件 `sam_vit_b_01ec64.pth` 存在于项目目录中。

### 运行系统

#### 1️⃣ 启动推理服务器

```bash
python main.py
```

**预期输出：**
```
==============================================
             球体粒径估计推理服务器
==============================================
Device: cuda
正在加载 SAM 模型 (这可能需要一些时间)...
✅ SAM 模型加载完毕!
✅ WebSocket 服务器已在 ws://0.0.0.0:8765 启动
等待 Atlas 客户端连接...
```

#### 2️⃣ 启动客户端（在另一个终端）

修改 [client.py](client.py) 中的服务器地址：

```python
SERVER_IP = "192.168.137.1"  # 改为服务器实际 IP
SERVER_PORT = 8765
```

然后运行：

```bash
python client.py
```

**预期输出：**
```
正在尝试打开摄像头设备: 0...
摄像头实际分辨率为: 1920x1080
成功连接到推理服务器: ws://192.168.137.1:8765
```

按 `q` 键退出。

## 📁 文件结构

```
sphererecognition/
├── main.py                    # 推理服务器主程序
├── client.py                  # 客户端程序
├── sam_vit_b_01ec64.pth       # SAM 模型权重文件
├── output/                    # 服务器输出目录（自动创建）
│   └── result_*.jpg          # 可视化结果图
├── detection_log.txt          # 检测日志文件
└── README.md                  # 本文件
```

## ⚙️ 配置参数

### [main.py](main.py) - 服务器配置

#### 网络配置
```python
HOST = "0.0.0.0"              # 监听所有网络接口
PORT = 8765                   # WebSocket 端口
SERVER_OUTPUT_DIR = "./output" # 结果保存目录
```

#### 模型配置
```python
SAM_CHECKPOINT = 'sam_vit_b_01ec64.pth'  # SAM 模型权重
SAM_MODEL_TYPE = "vit_b"                 # 模型类型
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 推理设备
```

#### 图像处理参数
```python
MAX_IMAGE_SIZE = 1024         # 最大处理尺寸（像素）
KNOWN_DIAMETERS_MM = [6, 8, 10, 12, 16, 20, 25]  # 已知粒径（毫米）
```

#### SAM 生成器参数
```python
SAM_GEN_CFG = {
    "points_per_side": 36,           # 网格采样点数
    "pred_iou_thresh": 0.90,         # IoU 阈值
    "stability_score_thresh": 0.95,  # 稳定性阈值
    "crop_n_layers": 1,              # 裁剪层数
    "min_mask_region_area": 90       # 最小掩码面积
}
```

#### 后处理参数
```python
MIN_AREA = 90                 # 最小轮廓面积（像素）
CIRCULARITY_THRESHOLD = 0.7   # 最小圆度阈值
FILTER_BORDER_OBJECTS = True  # 是否过滤边界对象
OVERLAP_THRESHOLD = 0.4       # 重叠阈值（去重）
```

### [client.py](client.py) - 客户端配置

```python
SERVER_IP = "192.168.137.1"   # 服务器 IP 地址
SERVER_PORT = 8765            # 服务器端口
VIDEO_DEVICE = 0              # 摄像头设备号
SEND_INTERVAL = 20            # 发送间隔（秒）
REQUEST_WIDTH = 1920          # 请求分辨率
REQUEST_HEIGHT = 1080
```

## 📊 工作流程

### 客户端流程

```
启动摄像头
    ↓
设置 1920x1080 分辨率
    ↓
连接到服务器 (WebSocket)
    ↓
持续显示摄像头预览
    ↓
每 20 秒发送一帧高质量 JPEG 图像
    ↓
后台接收服务器结果
    ↓
显示检测统计信息
```

### 服务器处理流程

```
接收客户端图像
    ↓
图像增强 (LAB色彩空间 + CLAHE + 锐化)
    ↓
调用 SAM 生成掩码
    ↓
分水岭算法分割粘连对象
    ↓
计算几何特征 & 过滤
    ├─ 面积过小 → 丢弃
    ├─ 不够圆 → 丢弃
    ├─ 触及边界 → 丢弃
    └─ 重叠重复 → 去重
    ↓
K-Means 聚类分类
    ↓
生成可视化结果图
    ├─ 绘制分割掩码（彩色覆盖）
    ├─ 标注粒径信息
    └─ 显示统计数据
    ↓
保存结果图到 output/ 目录
    ↓
发送 JSON 结果给客户端
```

## 📤 通信协议

### 客户端 → 服务器

**格式：** 二进制 JPEG 图像

**大小限制：** 最大 16 MB

### 服务器 → 客户端

**格式：** JSON

**成功响应示例：**
```json
{
  "status": "success",
  "total_count": 15,
  "stats": {
    "6": 2,
    "8": 3,
    "10": 5,
    "12": 4,
    "16": 1,
    "20": 0,
    "25": 0
  },
  "processing_time": "3.45"
}
```

**失败响应示例：**
```json
{
  "status": "error",
  "message": "在图像中未检测到合格的球体。",
  "processing_time": "2.10"
}
```

## 📈 输出结果

### 可视化图像

结果图像保存在 `output/` 目录，文件名格式：`result_YYYYMMDD_HHMMSS.jpg`

**图像内容：**
- 🎨 不同颜色代表不同粒径等级
- 🔵 半透明颜色覆盖标注每个检测到的球体
- 📝 每个球体上标注其分类的粒径 (mm)
- 📊 左上角显示统计信息：总数和各粒径数量