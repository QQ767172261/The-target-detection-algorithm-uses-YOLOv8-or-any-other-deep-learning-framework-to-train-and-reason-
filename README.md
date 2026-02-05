目标检测算法使用YOLOv8（或其他深度学习框架都可哟）来完成，对森林火灾烟雾数据集的训练及推理  识别森林中的火灾及烟雾。
@[toc]

森林火灾检测图像数据集】2w图片，nc=2 标签names: ['Fire', 'Smoke ']
名称：【‘火’，‘烟’】，共2w+张
标注文件为YOLO适用的xml格式。转成txt可以直接用于模型训练。

以下是针对【森林火灾检测图像数据集】的详细训练流程，包括数据准备、标签转换、模型训练、评估和部署。使用YOLOv8（或其他深度学习框架）来完成整个过程。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2fbc63a41def4b1680b0f6954627a39e.png)

### **1. 数据集准备**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/63b3953ee1a8462890121cc2e8ff27a4.png)

#### 数据集结构
确保你的数据集目录结构如下：
```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/
│       ├── img1001.jpg
│       ├── img1002.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.xml
    │   ├── img2.xml
    │   └── ...
    └── val/
        ├── img1001.xml
        ├── img1002.xml
        └── ...
```

---

### **2. 标签格式转换**

你的标注文件是YOLO适用的XML格式，需要将其转换为YOLO的TXT格式。

#### 转换脚本
以下是一个Python脚本，用于将Pascal VOC格式的XML文件转换为YOLO格式的TXT文件：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/94e40e2aa66747f4a347a22ee10a3047.png)


```python
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(xml_file, output_dir, class_mapping):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)

    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text.strip()  # 去除空格
        if cls_name not in class_mapping:
            continue
        cls_id = class_mapping[cls_name]

        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)

        x_center = (xmin + xmax) / 2.0 / img_w
        y_center = (ymin + ymax) / 2.0 / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    filename = os.path.splitext(os.path.basename(xml_file))[0]
    with open(os.path.join(output_dir, f"{filename}.txt"), 'w') as f:
        f.write("\n".join(yolo_lines))

# 示例用法
xml_dir = "path/to/xml"
output_dir = "path/to/yolo_labels"
class_mapping = {
    "Fire": 0,
    "Smoke": 1
}

os.makedirs(output_dir, exist_ok=True)
for xml_file in os.listdir(xml_dir):
    if xml_file.endswith(".xml"):
        convert_voc_to_yolo(os.path.join(xml_dir, xml_file), output_dir, class_mapping)
```

运行此脚本后，`labels/`目录中的XML文件将被转换为YOLO格式的TXT文件。

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dd0af76f99e04a9eab9c19e040163517.png)


### **3. 配置YOLOv8**

创建一个`dataset.yaml`文件，内容如下：
```yaml
train: path/to/train/images
val: path/to/val/images

nc: 2  # 类别数量
names: ['Fire', 'Smoke']  # 类别名称
```

确保路径正确，并根据你的实际目录结构调整。

---

### **4. 安装依赖**

安装YOLOv8及相关依赖：
```bash
pip install ultralytics opencv-python
```

---

### **5. 模型训练**

使用YOLOv8进行训练：
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 或选择其他模型如 yolov8s, yolov8m 等

# 开始训练
results = model.train(data='path/to/dataset.yaml', epochs=50, imgsz=640)
```

- `epochs`: 训练轮数，可以根据数据集大小调整。
- `imgsz`: 输入图像的尺寸，默认为640x640。

---

### **6. 模型评估**

在验证集上评估模型性能：
```python
metrics = model.val()
print(metrics)
```

这将输出模型的mAP（mean Average Precision）、Precision、Recall等指标。

---

### **7. 使用模型进行预测**

训练完成后，你可以使用该模型对新的图像进行预测：
```python
# 加载训练好的模型
model = YOLO('path/to/best.pt')

# 对单张图像进行预测
results = model('path/to/image.jpg')

# 可视化结果
for result in results:
    result.show()  # 显示检测结果
    result.save(filename='result.jpg')  # 保存检测结果
```

---

### **8. 构建GUI应用程序（可选）**

如果你希望构建一个简单的GUI应用程序来加载图像并显示检测结果，可以参考以下代码：

#### GUI代码
```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO
import cv2

class DetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO("path/to/best.pt")  # 加载训练好的模型

    def initUI(self):
        self.setWindowTitle("森林火灾检测")

        self.label = QLabel(self)
        self.label.setText("选择一张图像进行检测。")

        self.btn_load = QPushButton("加载图像", self)
        self.btn_load.clicked.connect(self.load_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.btn_load)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_path:
            self.detect_objects(file_path)

    def detect_objects(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img)

        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.label.setPixmap(QPixmap.fromImage(q_img))
        self.label.adjustSize()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DetectionApp()
    window.show()
    sys.exit(app.exec_())
```

---

### **9. 运行代码**

将上述代码保存为独立的Python文件，并运行：
```bash
python gui_app.py
```

---


