@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo 启动 Lecture2TeX 本地客户端（Local-First 模式，数据保存在本地 data\ 目录）...
python "%~dp0launch_client.py" %*
pause
