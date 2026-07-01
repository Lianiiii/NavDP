# 项目名称
go2部署navdp

## 环境依赖
本项目环境与 NavDP 保持一致，核心配置如下：

- 操作系统：Ubuntu 22.04 LTS
- ROS2 版本：Humble Hawksbill
- Python 版本：3.10+

### 部署步骤
1. 克隆仓库并拉取子模块
```bash
git clone https://github.com/Lianiiii/navdptogo2.git
cd navdptogo2
git submodule update --init --recursive

2.安装 Python 依赖
bash
3.运行
pip install -r requirements.txt
4.安装 Unitree SDK
bash
运行
cd unitree_sdk2_python
pip install .