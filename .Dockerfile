# Use official Python image as the base
FROM python:3.10-slim-bullseye

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Create required directories
RUN mkdir -p /Drowsiness

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends && \
    apt-get install -y \
    build-essential \
    curl\
    bash \
    vim \
    git \
    make && \
    apt-get clean -y && \
    rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip
# Install Azure CLI separately
RUN curl -sL https://aka.ms/InstallAzureCLIDeb | bash
# Set working directory
WORKDIR /Drowsiness

# Copy project files into the container
COPY . /UMT_DM

# Start the container with a Bash shell in /intelligent_driver_assistance
CMD ["bash"]
