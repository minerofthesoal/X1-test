from setuptools import setup, find_packages

setup(
    name="x1",
    version="0.1.0",
    description="X1 — a ~91M parameter causal language model built from scratch",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "regex>=2023.6.3",
        "tqdm>=4.65.0",
        "datasets>=2.14.0",
        "safetensors>=0.3.3",
        "accelerate>=0.21.0",
        "tensorboard>=2.13.0",
    ],
    entry_points={
        "console_scripts": [
            "x1-train=training.train:main",
            "x1-generate=inference.generate:main",
            "x1-tokenizer-train=tokenizer.train_tokenizer:main",
            "x1-convert-gguf=scripts.convert_to_gguf:main",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
