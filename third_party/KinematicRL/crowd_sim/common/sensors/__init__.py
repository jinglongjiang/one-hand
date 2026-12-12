from typing import Dict, Type

from .lidar import Lidar
from .coord_lidar import CoordinateLidar

sensor_factory: Dict[str, Type[Lidar]] = {}
sensor_factory["CoordinateLidar"] = CoordinateLidar

__all__ = ["sensor_factory"]
