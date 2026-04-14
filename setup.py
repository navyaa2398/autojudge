from setuptools import setup, find_packages

setup(
    name="autojudge",
    version="0.1.0",
    description="Scalable LLM-as-a-Judge Evaluation Framework",
    author="A Vaibhav",
    packages=find_packages(exclude=["tests*", "examples*"]),
    python_requires=">=3.10",
    install_requires=[
        "openai>=1.0.0",
        "anthropic>=0.20.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.27.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0", "pytest-cov", "httpx"],
    },
)
