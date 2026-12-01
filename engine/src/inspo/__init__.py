import warnings

# colour-science warns at import time about optional SciPy/Matplotlib features we do not use.
warnings.filterwarnings("ignore", module=r"colour\..*")

__version__ = "0.1.0"
