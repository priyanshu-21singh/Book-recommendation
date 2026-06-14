from setuptools import setup, find_packages

setup(
    name="book_recommendation_system",
    version="1.0.0",
    description="A production-quality hybrid book recommendation system using collaborative and content-based filtering.",
    author="BookAI Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "streamlit>=1.28.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.2.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0",
        "pillow>=10.0.0",
        "requests>=2.31.0",
        "python-dotenv>=1.0.0",
    ],
    entry_points={
        "console_scripts": [
            "train-models=train:main",
        ]
    },
)
