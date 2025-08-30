.PHONY: install

# 🛠️ Install with dev extras and CUDA index for PyTorch
install:
	pip install --upgrade pip && \
	pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
