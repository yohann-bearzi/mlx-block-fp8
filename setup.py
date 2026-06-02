from setuptools import setup
from mlx import extension

setup(
    name="mlx_block_fp8",
    version="0.0.1",
    description="Block FP8 (DeepSeek-V3 / MiMo) kernels for MLX, as an extension.",
    ext_modules=[extension.CMakeExtension("mlx_block_fp8._ext")],
    cmdclass={"build_ext": extension.CMakeBuild},
    packages=["mlx_block_fp8"],
    package_data={"mlx_block_fp8": ["*.so", "*.dylib", "*.metallib"]},
    zip_safe=False,
    python_requires=">=3.9",
)
