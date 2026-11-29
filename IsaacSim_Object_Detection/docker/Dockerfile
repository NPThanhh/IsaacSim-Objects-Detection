# Base image: ROS 2 Jazzy (Ubuntu 24.04 Noble)
FROM ros:jazzy

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PORT=5000

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-venv \
    python3-dev \
    python3-colcon-common-extensions \
    ros-jazzy-cv-bridge \
    ros-jazzy-sensor-msgs \
    ros-jazzy-std-msgs \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv --system-site-packages $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch \
    torchvision && \
    pip install --no-cache-dir \
    "numpy<2.0.0" \
    ultralytics \
    opencv-python-headless

WORKDIR /app
COPY . /app

RUN sed -i 's|executable=.*|executable=/opt/venv/bin/python3|' /app/ros2_ws/src/isaac_conveyor_sorter/setup.cfg && \
    /bin/bash -c "source /opt/ros/jazzy/setup.bash && cd /app/ros2_ws && colcon build"

EXPOSE 5000
CMD ["python3", "web_gui/server.py"]
