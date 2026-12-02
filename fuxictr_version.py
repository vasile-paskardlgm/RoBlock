"""Validate the FuxiCTR API version used by the release."""

import fuxictr
from packaging.version import Version


def check_fuxictr_version():
    if Version(fuxictr.__version__) < Version("2.3.2"):
        raise RuntimeError("RoBlock requires fuxictr>=2.3.2; install requirements.txt.")
