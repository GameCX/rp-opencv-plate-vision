#!/usr/bin/env bash
set -e

echo "=== 1. Установка системных пакетов (Aravis, GObject, OpenCV) ==="
sudo apt update
sudo apt install -y \
    gir1.2-aravis-0.8 \
    libaravis-dev \
    python3-gi \
    python3-gi-cairo \
    python3-opencv \
    python3-venv \
    python3-pip \
    llvm-dev

echo "=== 2. Настройка буфера USB3 (usbfs_memory_mb = 1000) ==="
sudo sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'

# Делаем настройку постоянной после перезагрузки Raspberry Pi
if [ -f /boot/firmware/cmdline.txt ]; then
    CMDLINE="/boot/firmware/cmdline.txt"
elif [ -f /boot/cmdline.txt ]; then
    CMDLINE="/boot/cmdline.txt"
else
    CMDLINE=""
fi

if [ -n "$CMDLINE" ] && ! grep -q "usbcore.usbfs_memory_mb" "$CMDLINE"; then
    sudo sed -i 's/$/ usbcore.usbfs_memory_mb=1000/' "$CMDLINE"
    echo "Параметр usbcore.usbfs_memory_mb=1000 добавлен в $CMDLINE"
fi

echo "=== 3. Создание виртуального окружения (.venv) ==="
# --system-site-packages обязателен, чтобы видеть системные gi (Aravis) и cv2
python3 -m venv --system-site-packages .venv

echo "=== 4. Установка Python-зависимостей ==="
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo ""
echo "=========================================================="
echo "Готово! Чтобы активировать окружение в текущем терминале, выполните:"
echo "source .venv/bin/activate"
echo "=========================================================="
